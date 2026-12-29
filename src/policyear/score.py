"""Scorer: with attribution.py and construction.py (scorer side too), the only modules besides the renderer that read
truth/. Same scorer for PolicyEar and every baseline."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from policyear.baselines import (
    ENTITY_WEIGHT,
    EditCounts,
    edit_counts,
    entity_denominators,
    entity_weighted,
    normalised_cer,
    normalised_chars,
    normalised_wer,
    normalised_words,
    raw_wer,
)
from policyear.dataset import dataset_sha256, read_truth, read_utterances
from policyear.extract import DIGIT_TYPES, SUPPORTED_TYPES, extract_slots_detailed
from policyear.runs import read_run
from policyear.slots import SLOT_TYPES, Outcome
from policyear.validators import validate

SPLITS = ("dev", "heldout", "all")


@dataclass(frozen=True)
class SlotCounts:
    n: int = 0
    correct: int = 0
    silent: int = 0
    detectable: int = 0
    missing: int = 0

    @property
    def errors(self) -> int:
        return self.silent + self.detectable + self.missing

    @property
    def error_rate(self) -> float:
        return self.errors / self._observed()

    @property
    def silent_rate(self) -> float:
        return self.silent / self._observed()

    def _observed(self) -> int:
        if self.n == 0:
            raise ValueError("no observations: a rate over zero slots is undefined")
        return self.n

    def plus(self, other: SlotCounts) -> SlotCounts:
        return SlotCounts(
            n=self.n + other.n,
            correct=self.correct + other.correct,
            silent=self.silent + other.silent,
            detectable=self.detectable + other.detectable,
            missing=self.missing + other.missing,
        )

    def counted(self, outcome: Outcome) -> SlotCounts:
        """These counts with one more observation of `outcome`."""
        return replace(self, n=self.n + 1, **{outcome: getattr(self, outcome) + 1})

    def as_dict(self) -> dict[str, int]:
        return {"n": self.n, "correct": self.correct, "silent": self.silent, "detectable": self.detectable,
                "missing": self.missing, "errors": self.errors}


@dataclass(frozen=True)
class Provenance:
    """Where a score came from, so the gate can refuse to compare runs or thresholds that do not belong together."""
    dataset_sha256: str
    backend: str
    stt_model: str
    channels: tuple[str, ...]                 # the channels scored
    keys: frozenset[tuple[str, str, str]]     # every (clip_id, channel, split) of the run on those channels
    splits: tuple[str, ...] = ("dev", "heldout")  # the splits the run was transcribed on


@dataclass(frozen=True)
class JoinCounts:
    """How often a digit-type value needed a digit-group join (extract.Extraction.joins) on one split."""
    n: int = 0
    joined: int = 0           # observations whose value needed at least one join
    joined_correct: int = 0   # of those, how many came out right
    kinds: tuple[tuple[str, int], ...] = ()  # join kind -> observations that needed it

    def counted(self, kinds: Sequence[str], correct: bool) -> JoinCounts:
        tally = dict(self.kinds)
        for kind in kinds:
            tally[kind] = tally.get(kind, 0) + 1
        return JoinCounts(self.n + 1, self.joined + bool(kinds), self.joined_correct + (bool(kinds) and correct),
                          tuple(sorted(tally.items())))

    def as_dict(self) -> dict:
        return {"n": self.n, "joined": self.joined, "joined_correct": self.joined_correct, "kinds": dict(self.kinds)}


@dataclass(frozen=True)
class ClipScore:
    """One transcript (one clip on one channel) scored on its own: what score_run sums over a split, and what a
    bootstrap resample of utterances sums over the resampled ones."""
    utt_id: str
    channel: str
    outcomes: tuple[tuple[str, Outcome], ...]          # (slot type, outcome) per truth slot of a scored type
    joins: tuple[tuple[str, tuple[str, ...], bool], ...]  # (digit type, join kinds, value right) per digit slot
    edits: EditCounts


@dataclass(frozen=True)
class RunScore:
    run: Path
    split: str
    clips: int
    slots: dict[str, SlotCounts]          # per slot type, observations over every clip in the split
    baselines: dict[str, float]           # "wer", "cer", "ew_wer", "eer", "raw_wer"
    denominators: dict[str, int] = field(default_factory=dict)  # ref words, ref chars, entity weight, entity spans
    provenance: Provenance | None = None  # always set by score_run; None only for scores built in memory (tests)
    joins: dict[str, JoinCounts] = field(default_factory=dict)  # digit-type slot -> join counts
    per_clip: tuple[ClipScore, ...] = ()  # set by score_run, in transcript order; empty for scores built in memory

    @property
    def silent_total(self) -> SlotCounts:
        total = SlotCounts()
        for counts in self.slots.values():
            total = total.plus(counts)
        return total


def baseline_scores(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    """Every baseline on the same clips: normalised WER and CER, entity-weighted WER and entity error rate (weight
    baselines.ENTITY_WEIGHT), and raw WER (a reference row, never gated). The corpus definition: score_run sums
    per-clip EditCounts instead, and tests/test_score_resample.py checks the two agree exactly."""
    ew_wer, eer = entity_weighted(refs, hyps)
    return {"wer": normalised_wer(refs, hyps), "cer": normalised_cer(refs, hyps), "ew_wer": ew_wer, "eer": eer,
            "raw_wer": raw_wer(refs, hyps)}


def baseline_denominators(refs: Sequence[str]) -> dict[str, int]:
    """One unit of each gated baseline is 1 / its denominator: reference words, characters, units of entity weight
    (rounded down, so the floor is never finer than one unit), entity spans."""
    weight, spans = entity_denominators(refs)
    return {"wer": normalised_words(refs), "cer": normalised_chars(refs), "ew_wer": int(weight), "eer": spans}


def classify(slot_type: str, truth_value: str, extracted: str | None, context: Mapping[str, str]) -> Outcome:
    if extracted is None:
        return "missing"
    if extracted == truth_value:
        return "correct"
    return "silent" if validate(slot_type, extracted, context) else "detectable"


def score_run(
    dataset_dir: Path, run_dir: Path, split: str = "heldout", channels: Sequence[str] | None = None,
    entity_weight: float = ENTITY_WEIGHT,
) -> RunScore:
    """Score a run's transcripts on one split (dev, heldout or all), optionally on a subset of its channels. A run
    transcribed on one split cannot be scored on another (ValueError naming the split). entity_weight is the
    entity-weighted WER's weight inside entity spans (`policyear table --entity-weight` varies it)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    info, transcripts = read_run(run_dir)
    wanted_splits = ("dev", "heldout") if split == "all" else (split,)
    lacking = [s for s in wanted_splits if s not in info.splits]
    if lacking:
        raise ValueError(f"run {run_dir} holds no {' or '.join(lacking)} split (it was transcribed on "
                         f"{', '.join(info.splits)} only)")
    if info.dataset_sha256 != dataset_sha256(dataset_dir):
        raise ValueError(f"run {run_dir} was made on another dataset than {dataset_dir}")
    wanted = set(info.channels if channels is None else channels)
    if not wanted <= set(info.channels):
        raise ValueError(f"run {run_dir} has no channel {', '.join(sorted(wanted - set(info.channels)))}")
    utterances, truth = read_utterances(dataset_dir), read_truth(dataset_dir)
    per_clip = []
    for (_, channel), (utt_id, text) in sorted(transcripts.items()):
        utt = utterances[utt_id]
        if channel not in wanted or utt.split not in wanted_splits:
            continue
        extraction = extract_slots_detailed(text, utt.asked, utt.context)
        outcomes, joins = [], []
        for slot in truth[utt_id].slots:
            got = extraction.values.get(slot.type)
            if slot.type in SUPPORTED_TYPES:
                outcomes.append((slot.type, classify(slot.type, slot.value, got, utt.context)))
            if slot.type in DIGIT_TYPES:
                joins.append((slot.type, extraction.joins.get(slot.type, ()), got == slot.value))
        per_clip.append(ClipScore(utt_id, channel, tuple(outcomes), tuple(joins),
                                  edit_counts(truth[utt_id].written, text, entity_weight)))
    if not per_clip:
        raise ValueError(f"run {run_dir} has no transcripts on the {split} split and channels {sorted(wanted)}")
    provenance = Provenance(
        dataset_sha256=info.dataset_sha256,
        backend=info.backend,
        stt_model=info.stt_model,
        channels=tuple(c for c in info.channels if c in wanted),
        keys=frozenset((clip, ch, utterances[utt_id].split) for (clip, ch), (utt_id, _) in transcripts.items()
                       if ch in wanted),
        splits=info.splits,
    )
    return aggregate(per_clip, Path(run_dir), split, provenance)


def aggregate(per_clip: Sequence[ClipScore], run: Path, split: str, provenance: Provenance | None) -> RunScore:
    """Sum per-clip scores into a RunScore. A clip listed twice counts twice (a bootstrap resample)."""
    if not per_clip:
        raise ValueError("no clips to score")
    slots = {t: SlotCounts() for t in SLOT_TYPES if t in SUPPORTED_TYPES}
    joins: dict[str, JoinCounts] = {}
    edits = EditCounts()
    for clip in per_clip:
        for slot_type, outcome in clip.outcomes:
            slots[slot_type] = slots[slot_type].counted(outcome)
        for slot_type, kinds, correct in clip.joins:
            joins[slot_type] = joins.get(slot_type, JoinCounts()).counted(kinds, correct)
        edits = edits.plus(clip.edits)
    return RunScore(
        run=run, split=split, clips=len(per_clip), slots=slots, baselines=edits.rates(),
        denominators=edits.units(), provenance=provenance,
        joins={t: joins[t] for t in DIGIT_TYPES if t in joins}, per_clip=tuple(per_clip),
    )


def resample(score: RunScore, utt_ids: Iterable[str]) -> RunScore:
    """The score over these utterances (each listed once per draw, so a bootstrap resample's repeats count), every
    channel of each. Keeps the full score's provenance: the resample is a weighting of the same clips."""
    by_utt: dict[str, list[ClipScore]] = {}
    for clip in score.per_clip:
        by_utt.setdefault(clip.utt_id, []).append(clip)
    if not by_utt:
        raise ValueError("this score holds no per-clip scores to resample")
    chosen = [clip for utt_id in utt_ids for clip in by_utt[utt_id]]
    return aggregate(chosen, score.run, score.split, score.provenance)
