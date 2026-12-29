"""The CI gate: base run vs candidate run on the held-out split.

policyear gate --baseline-run A --candidate-run B [--dataset DIR] [--split heldout]
               [--metric policyear|wer|cer|entity]
Exit 0 pass, 1 regression, 2 no verdict (stderr says why; never a traceback).

Every gate decides with the exact paired sign-flip test at decision time (thresholds.py): per metric, the base and
the candidate are paired utterance by utterance (every channel of a clip pooled). A gate's metrics are combined by
Tarone's K: K = thresholds.tarone_k over the movers (utterances with a nonzero difference) of the gate's non-blind
metrics, at most the gate's M; a metric that can reach ALPHA / K (2^-movers <= ALPHA / K) blocks when
p <= ALPHA / K, any other is untestable and cannot block. Nothing is calibrated beforehand: the gate needs no reruns
and no thresholds file.

Room to rise is counted from both runs, so which metrics are blind does not depend on which run is the base.
policyear (default): one metric per slot type (its wrong observations) and the total silent count, pooled over the
slot types that are not blind in this decision. A slot type with fewer than MIN_INSTANCES observations on the split,
or with fewer utterances with room to rise (a correct observation of the type in the base or the candidate) than
thresholds.min_units(1) = 5, is reported as blind and skipped; when every slot type is skipped the verdict is no
verdict, never pass. The silent total is blind, and cannot block, when fewer utterances than that hold a non-silent
observation of a seeing type in either run.
wer / cer / entity: the same test on word edits, character edits, or (the entity-weighted cost, entity spans with an
error); eer is blind under MIN_INSTANCES spans or too few utterances with a span right in either run.
Output (stdout), the metric line, the family line, one line per metric, then the verdict:
    metric: policyear | wer | cer | entity
    family K <k> of M <m>
    slot <type> error <base> -> <cand> (delta <+d>, p <p>, level <ALPHA/K>, rise to block <r>) <state>
    silent total <base> -> <cand> (delta <+d>, p <p>, level <ALPHA/K>, rise to block <r>) <state>
    slot <type> error blind (<why>)
    verdict: PASS | REGRESSION | NO VERDICT
<state> is BLOCK, ok, or untestable (<n> utterances moved). Deltas and rises to block are in rate units (over the
metric's denominator on the split); an untestable metric has no rise to block ("n/a", "n/a (no change)" when it did
not move). No verdict also when a run is missing or unreadable, or the two runs cover different clips, splits or
datasets.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from policyear.baselines import EditCounts
from policyear.runs import read_run
from policyear.score import SPLITS, ClipScore, RunScore, SlotCounts, score_run
from policyear.slots import SLOT_TYPES
from policyear.thresholds import ALPHA, GATE_M, can_reach, min_units, movers, sign_flip_test, tarone_k

GATES: tuple[str, ...] = ("policyear", "wer", "cer", "entity")
EXIT_PASS, EXIT_REGRESSION, EXIT_NO_VERDICT = 0, 1, 2
MIN_INSTANCES = 10
GATE_METRICS = {"wer": ("wer",), "cer": ("cer",), "entity": ("ew_wer", "eer")}
# Per baseline metric: the EditCounts field each utterance's difference is taken of, and the rate's denominator.
_EDITS = {"wer": ("wer_errors", "wer_ref"), "cer": ("cer_errors", "cer_ref"), "ew_wer": ("ew_errors", "ew_weight"),
          "eer": ("eer_wrong", "spans")}


@dataclass(frozen=True)
class GateOutcome:
    gate: str
    verdict: Literal["pass", "regression", "no_verdict"]
    deltas: dict[str, float] = field(default_factory=dict)
    # metric -> the rise to block in this decision (rate units), None when no attainable rise could block
    thresholds: dict[str, float | None] = field(default_factory=dict)
    blocked_on: tuple[str, ...] = ()
    blind: tuple[str, ...] = ()
    reason: str = ""
    blind_why: dict[str, str] = field(default_factory=dict)  # metric -> why it is blind
    levels: dict[str, tuple[float, float]] = field(default_factory=dict)  # metric -> (base, candidate) value
    p_values: dict[str, float] = field(default_factory=dict)  # metric -> exact sign-flip p
    k: int | None = None  # Tarone's K this decision used (None only for no verdict)
    untestable: tuple[str, ...] = ()  # gated metrics that could not reach ALPHA / K, in output order
    movers: dict[str, int] = field(default_factory=dict)  # gated metric -> utterances with a nonzero difference


class _NoVerdict(Exception):
    pass


def decide(base: RunScore, cand: RunScore, gate: str = "policyear") -> GateOutcome:
    """One gate's decision on a candidate against the base, both scored on the same split and clips, with their
    per-clip scores (score_run keeps them; the test pairs utterances)."""
    if gate not in GATES:
        raise ValueError(f"unknown gate {gate!r}; known: {', '.join(GATES)}")
    refusal = comparable(base, cand)
    if refusal:
        return GateOutcome(gate, "no_verdict", reason=refusal)
    if not base.per_clip or not cand.per_clip:
        return GateOutcome(gate, "no_verdict", reason="the scores hold no per-clip scores to pair utterances by")
    try:
        units = _paired_units(base, cand)
        if gate == "policyear":
            return _decide_slots(base, cand, units)
        return _decide_metrics(base, cand, units, gate)
    except _NoVerdict as exc:
        return GateOutcome(gate, "no_verdict", reason=str(exc))


def comparable(base: RunScore, cand: RunScore) -> str:
    """Why the two scores cannot be compared, or "" when they can. The one check the bench and the gate CLI share:
    same split; same dataset; the base holds every split the candidate holds, and the same full set of
    (clip_id, channel) keys over those splits, not only the scored one. Scores built by score_run always carry
    their provenance; for scores built in memory (unit tests) only the splits and the clip count can be checked."""
    if base.split != cand.split:
        return f"the two runs were scored on different splits ({base.split}, {cand.split})"
    b, c = base.provenance, cand.provenance
    if b is None or c is None:
        return "" if base.clips == cand.clips else f"the two runs cover different clips ({base.clips}, {cand.clips})"
    if b.dataset_sha256 != c.dataset_sha256:
        return "the two runs were made on different datasets"
    lacking = [s for s in c.splits if s not in b.splits]
    if lacking:
        return f"the base run holds no {' or '.join(lacking)} split, which the candidate holds"
    base_keys = frozenset(k for k in b.keys if k[2] in c.splits)  # the full set over the candidate's splits
    if base_keys != c.keys:
        return (f"the two runs cover different clips: {len(base_keys - c.keys)} (clip_id, channel) pairs only in the "
                f"base, {len(c.keys - base_keys)} only in the candidate, over the {', '.join(c.splits)} split(s)")
    return ""


@dataclass
class _Unit:
    """One utterance's counts in one run: every channel of its clip pooled."""
    outcomes: dict[str, list[str]] = field(default_factory=dict)  # slot type -> outcomes of its observations
    edits: EditCounts = field(default_factory=EditCounts)

    def count(self, slot: str, wanted: Callable[[str], bool]) -> int:
        return sum(1 for o in self.outcomes.get(slot, ()) if wanted(o))


Paired = list[tuple[_Unit, _Unit]]


def _units(clips: Iterable[ClipScore]) -> dict[tuple[str, int], _Unit]:
    """Units keyed by (utterance, copy): a bootstrap resample lists an utterance's clips once per draw, and each copy
    is a unit of its own (the k-th copy of a clip on a channel belongs to the k-th copy of its utterance)."""
    seen: dict[tuple[str, str], int] = {}
    units: dict[tuple[str, int], _Unit] = {}
    for clip in clips:
        copy = seen.get((clip.utt_id, clip.channel), 0)
        seen[clip.utt_id, clip.channel] = copy + 1
        unit = units.setdefault((clip.utt_id, copy), _Unit())
        for slot, outcome in clip.outcomes:
            unit.outcomes.setdefault(slot, []).append(outcome)
        unit.edits = unit.edits.plus(clip.edits)
    return units


def _paired_units(base: RunScore, cand: RunScore) -> Paired:
    b, c = _units(base.per_clip), _units(cand.per_clip)
    if set(b) != set(c):
        raise _NoVerdict(f"the two runs hold different utterances ({len(set(b) - set(c))} only in the base, "
                         f"{len(set(c) - set(b))} only in the candidate)")
    return [(b[k], c[k]) for k in sorted(b)]


BLIND_UNITS = min_units(1)  # no K is below 1, so fewer utterances with room to rise can never reach ALPHA


@dataclass(frozen=True)
class _Metric:
    """One gated metric of a decision, before the family's K is known."""
    key: str
    diffs: list[float]
    denominator: float          # rate units: the rise to block is reported over this
    level: tuple[float, float]  # (base, candidate) value


@dataclass(frozen=True)
class _Family:
    k: int
    blocked: tuple[str, ...]
    untestable: tuple[str, ...]
    p_values: dict[str, float]
    rises: dict[str, float | None]
    movers: dict[str, int]


def _test_family(metrics: list[_Metric], m: int) -> _Family:
    """Tarone's K over the family, then each metric's exact test at ALPHA / K (untestable ones cannot block)."""
    moved = {x.key: movers(x.diffs) for x in metrics}
    k = tarone_k(list(moved.values()), m)
    blocked, untestable = [], []
    p_values: dict[str, float] = {}
    rises: dict[str, float | None] = {}
    for x in metrics:
        p, crit = sign_flip_test(x.diffs, k)
        p_values[x.key] = p
        if not can_reach(moved[x.key], k):
            untestable.append(x.key)
            rises[x.key] = None
            continue
        rises[x.key] = None if crit is None else crit / x.denominator
        if p <= ALPHA / k:
            blocked.append(x.key)
    return _Family(k, tuple(blocked), tuple(untestable), p_values, rises, moved)


def _blind_why(room: int) -> str:
    return f"no rise could block: {room} utterances with room to rise, fewer than {BLIND_UNITS}"


def _outcome(gate: str, metrics: list[_Metric], blind_why: dict[str, str]) -> GateOutcome:
    family = _test_family(metrics, GATE_M[gate])
    return GateOutcome(
        gate, "regression" if family.blocked else "pass",
        deltas={x.key: x.level[1] - x.level[0] for x in metrics}, thresholds=family.rises,
        blocked_on=family.blocked, blind=tuple(blind_why), blind_why=blind_why,
        levels={x.key: x.level for x in metrics}, p_values=family.p_values, k=family.k,
        untestable=family.untestable, movers=family.movers,
    )


def _wrong(outcome: str) -> bool:
    return outcome != "correct"


def _decide_slots(base: RunScore, cand: RunScore, units: Paired) -> GateOutcome:
    metrics: list[_Metric] = []
    blind_why: dict[str, str] = {}
    seeing: list[str] = []
    for slot in (t for t in SLOT_TYPES if t in base.slots and base.slots[t].n > 0):
        key = f"slot:{slot}"
        b, c = base.slots[slot], cand.slots.get(slot, SlotCounts())
        if c.n != b.n:
            raise _NoVerdict(f"{key} has {b.n} observations in the base run and {c.n} in the candidate")
        if b.n < MIN_INSTANCES:
            blind_why[key] = f"{b.n} observations, fewer than {MIN_INSTANCES}"
            continue
        room = sum(1 for bu, cu in units if bu.count(slot, lambda o: o == "correct")
                   or cu.count(slot, lambda o: o == "correct"))
        if room < BLIND_UNITS:
            blind_why[key] = _blind_why(room)
            continue
        seeing.append(slot)
        diffs = [float(cu.count(slot, _wrong) - bu.count(slot, _wrong)) for bu, cu in units]
        metrics.append(_Metric(key, diffs, b.n, (b.error_rate, c.error_rate)))
    if not seeing:
        why = "; ".join(f"{k}: {v}" for k, v in blind_why.items()) or "no slot type is scored"
        return GateOutcome("policyear", "no_verdict", blind=tuple(blind_why), blind_why=blind_why,
                           reason=f"every slot type is blind ({why})")
    b_total, c_total = _pool(base, seeing), _pool(cand, seeing)

    def silent(u: _Unit) -> int:
        return sum(u.count(t, lambda o: o == "silent") for t in seeing)

    def has_room(u: _Unit) -> bool:
        return any(u.count(t, lambda o: o != "silent") for t in seeing)

    room = sum(1 for bu, cu in units if has_room(bu) or has_room(cu))
    total = _Metric("silent:total", [float(silent(cu) - silent(bu)) for bu, cu in units], b_total.n,
                    (b_total.silent_rate, c_total.silent_rate))
    if room < BLIND_UNITS:
        blind_why["silent:total"] = _blind_why(room)
        outcome = _outcome("policyear", metrics, blind_why)
        # the silent total's level is still reported beside its blind line
        return replace(outcome, levels={**outcome.levels, total.key: total.level},
                       deltas={**outcome.deltas, total.key: total.level[1] - total.level[0]})
    return _outcome("policyear", [*metrics, total], blind_why)


def _pool(score: RunScore, slots: list[str]) -> SlotCounts:
    total = SlotCounts()
    for slot in slots:
        total = total.plus(score.slots[slot])
    return total


def _decide_metrics(base: RunScore, cand: RunScore, units: Paired, gate: str) -> GateOutcome:
    metrics: list[_Metric] = []
    blind_why: dict[str, str] = {}
    for metric in GATE_METRICS[gate]:
        if metric not in base.baselines or metric not in cand.baselines:
            raise _NoVerdict(f"{metric} was not computed for these runs")
        numerator, denominator = _EDITS[metric]
        rate_units = sum(getattr(bu.edits, denominator) for bu, _ in units)
        if rate_units <= 0:
            raise _NoVerdict(f"{metric} has no denominator in the base score")
        if metric == "eer":
            spans = base.denominators.get(metric, 0)
            if spans < MIN_INSTANCES:
                blind_why[metric] = f"{spans} entity spans, fewer than {MIN_INSTANCES}"
                continue
            room = sum(1 for bu, cu in units if bu.edits.eer_wrong < bu.edits.spans
                       or cu.edits.eer_wrong < cu.edits.spans)
        else:
            room = len(units)  # an insertion can always add an edit
        if room < BLIND_UNITS:
            blind_why[metric] = _blind_why(room)
            continue
        diffs = [float(getattr(cu.edits, numerator) - getattr(bu.edits, numerator)) for bu, cu in units]
        metrics.append(_Metric(metric, diffs, rate_units, (base.baselines[metric], cand.baselines[metric])))
    if not metrics:
        return GateOutcome(gate, "no_verdict", blind=tuple(blind_why), blind_why=blind_why,
                           reason="every metric of this gate is blind")
    return _outcome(gate, metrics, blind_why)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="default: the dataset named in the baseline's run.json")
    parser.add_argument("--split", choices=SPLITS, default="heldout")
    parser.add_argument("--metric", choices=GATES, default="policyear")


def gate_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="policyear gate", description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    return run_gate(parser.parse_args(argv))


def run_gate(args: argparse.Namespace) -> int:
    """Score both runs, decide, print one line per metric and the verdict. Exit 0, 1 or 2."""
    print(f"metric: {args.metric}")
    try:
        base_info, _ = read_run(args.baseline_run)
        read_run(args.candidate_run)
        dataset = args.dataset or base_info.dataset
        base = score_run(dataset, args.baseline_run, args.split)
        cand = score_run(dataset, args.candidate_run, args.split)
    except (FileNotFoundError, ValueError) as exc:  # the refusals read_run and score_run raise on purpose
        if os.environ.get("POLICYEAR_DEBUG"):
            traceback.print_exc()
        return _no_verdict(str(exc))
    outcome = decide(base, cand, args.metric)
    for line in outcome_lines(outcome, base):
        print(line)
    if outcome.verdict == "no_verdict":
        return _no_verdict(outcome.reason)
    print("verdict: " + ("REGRESSION" if outcome.verdict == "regression" else "PASS"))
    return EXIT_REGRESSION if outcome.verdict == "regression" else EXIT_PASS


def _no_verdict(reason: str) -> int:
    print("verdict: NO VERDICT")
    print(f"no verdict: {reason}", file=sys.stderr)
    return EXIT_NO_VERDICT


def outcome_lines(outcome: GateOutcome, base: RunScore) -> list[str]:
    """The family line and the per-metric lines of the gate's output (module docstring), in SLOT_TYPES order then
    silent total."""
    lines = [] if outcome.k is None else [f"family K {outcome.k} of M {GATE_M[outcome.gate]}"]
    if outcome.gate == "policyear":
        metrics = [f"slot:{t}" for t in SLOT_TYPES if t in base.slots] + ["silent:total"]
    else:
        metrics = list(GATE_METRICS[outcome.gate])
    for metric in metrics:
        if metric == "silent:total":
            name = "silent total"
        elif metric.startswith("slot:"):
            name = f"slot {metric.removeprefix('slot:')} error"
        else:
            name = metric
        if metric in outcome.blind_why:
            lines.append(f"{name} blind ({outcome.blind_why[metric]})")
        elif metric in outcome.p_values and outcome.k is not None:
            b, c = outcome.levels[metric]
            moved = outcome.movers.get(metric, 0)
            if metric in outcome.blocked_on:
                verdict = "BLOCK"
            elif metric in outcome.untestable:
                verdict = f"untestable ({moved} utterances moved)"
            else:
                verdict = "ok"
            rise = outcome.thresholds.get(metric)
            shown = f"{rise:.4f}" if rise is not None else ("n/a (no change)" if moved == 0 else "n/a")
            lines.append(f"{name} {b:.4f} -> {c:.4f} (delta {outcome.deltas[metric]:+.4f}, "
                         f"p {outcome.p_values[metric]:.4g}, level {ALPHA / outcome.k:.4g}, rise to block "
                         f"{shown}) {verdict}")
    return lines
