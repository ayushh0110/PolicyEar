"""Baselines, run on the same clips by the same scorer. References are truth `written` (how a careful human
transcriber writes the turn). Normalised WER and CER run after Whisper's EnglishTextNormalizer, which re-reads every
numeral as an int, so they cannot see a dropped leading zero ("02139" and "2139" both normalise to "2139").

entity_weighted: an entity-aware score in the spirit of the vendors' entity-accuracy metrics. Entity
spans are tagged on the reference written form, generically (no catalogue, no slot truth):
tokens containing a digit or '$', upper-case alphanumeric runs, and Title-Case words that do not start a sentence
(names, months); consecutive Title-Case words form one span. Both sides go through `entity_normalise`, Whisper's
normaliser with numerals hidden from its number step, so every digit is compared as written. Each span and the
text between spans are normalised separately. Alignment is word-level Levenshtein on normalised tokens; a
substituted or deleted reference token costs its weight (ENTITY_WEIGHT inside entity spans, 1 outside), an
insertion costs 1; ew_wer = weighted errors / total reference weight. eer = entity spans with any aligned error /
entity spans.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import jiwer

from policyear.whisper_normalizer import EnglishTextNormalizer
from policyear.whisper_normalizer.english import EnglishNumberNormalizer

ENTITY_WEIGHT = 3.0  # our choice, from no source; `policyear table --entity-weight` varies it.


@cache
def _normaliser() -> EnglishTextNormalizer:
    return EnglishTextNormalizer()


def normalise(text: str) -> str:
    """EnglishTextNormalizer, the normalisation Whisper's own WER numbers use."""
    return str(_normaliser()(text))


# While Whisper's number step runs, each ASCII digit is swapped for a private-use character. That step reads only
# characters that match \d and number words, so a numeral passes through it untouched and comes back digit for digit.
_HIDE_DIGITS = str.maketrans({str(d): chr(0xE000 + d) for d in range(10)})
_SHOW_DIGITS = str.maketrans({chr(0xE000 + d): str(d) for d in range(10)})
_LETTER_DIGIT = re.compile(r"([a-z])([0-9])")
_DIGIT_LETTER = re.compile(r"([0-9])([a-z])")
_ORDINAL_SUFFIX = re.compile(r"([0-9])\s+(st|nd|rd|th|s)\b")


@cache
def _entity_normaliser() -> EnglishTextNormalizer:
    """EnglishTextNormalizer whose number step reads number words and never re-reads a numeral. The letter/digit
    split and the ordinal-suffix rule of that step's preprocess run first, on the real digits (neither changes a
    digit); then the digits are hidden for the rest of it."""
    normaliser = EnglishTextNormalizer()
    number_words = EnglishNumberNormalizer()

    def numerals_kept(s: str) -> str:
        s = _ORDINAL_SUFFIX.sub(r"\1\2", _DIGIT_LETTER.sub(r"\1 \2", _LETTER_DIGIT.sub(r"\1 \2", s)))
        return str(number_words(s.translate(_HIDE_DIGITS))).translate(_SHOW_DIGITS)

    normaliser.standardize_numbers = numerals_kept
    return normaliser


def entity_normalise(text: str) -> str:
    """Whisper's EnglishTextNormalizer, except that a numeral written in digits keeps every digit in order (no int()
    re-read, so no dropped leading zero; no '1' -> 'one'; no '$12.00' -> '$12'). Spoken numbers are still read
    ('zero two one three nine' -> '02139'). On text with no ASCII digit it equals `normalise`."""
    if any("\ue000" <= c <= "\ue009" for c in text):
        raise ValueError("text holds the private-use characters entity_normalise hides digits as")
    return str(_entity_normaliser()(text))


def normalised_words(refs: Sequence[str]) -> int:
    """Reference words after normalisation: the WER denominator, and so one unit of WER is 1 / this."""
    return sum(len(normalise(r).split()) for r in refs)


def normalised_wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus WER (jiwer 4.0.0) after EnglishTextNormalizer on both sides."""
    if len(refs) != len(hyps) or not refs:
        raise ValueError(f"need matching, non-empty reference and hypothesis lists ({len(refs)} vs {len(hyps)})")
    norm_refs = [normalise(r) for r in refs]
    if any(not r.strip() for r in norm_refs):
        raise ValueError("a reference is empty after normalisation; WER is undefined for it")
    return float(jiwer.wer(norm_refs, [normalise(h) for h in hyps]))


def normalised_chars(refs: Sequence[str]) -> int:
    """Reference characters after normalisation (spaces included, as jiwer counts them): the CER denominator."""
    return sum(len(normalise(r)) for r in refs)


def normalised_cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus CER (jiwer 4.0.0) after EnglishTextNormalizer on both sides."""
    norm_refs, norm_hyps = _normalised_pairs(refs, hyps)
    return float(jiwer.cer(norm_refs, norm_hyps))


def raw_wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Reference row only: jiwer WER with no normalisation at all (case and punctuation count)."""
    if len(refs) != len(hyps) or not refs:
        raise ValueError(f"need matching, non-empty reference and hypothesis lists ({len(refs)} vs {len(hyps)})")
    if any(not r.split() for r in refs):
        raise ValueError("a reference is empty; WER is undefined for it")
    return float(jiwer.wer(list(refs), [h if h.strip() else "" for h in hyps]))


def _normalised_pairs(refs: Sequence[str], hyps: Sequence[str]) -> tuple[list[str], list[str]]:
    if len(refs) != len(hyps) or not refs:
        raise ValueError(f"need matching, non-empty reference and hypothesis lists ({len(refs)} vs {len(hyps)})")
    norm_refs = [normalise(r) for r in refs]
    if any(not r.strip() for r in norm_refs):
        raise ValueError("a reference is empty after normalisation; the error rate is undefined for it")
    return norm_refs, [normalise(h) for h in hyps]


# ---- entity-weighted WER and entity error rate ----

_TOKEN = re.compile(r"\S+")
_EDGE_PUNCT = "\"'()[]{},.;:!?"
_SENTENCE_END = (".", "?", "!")


def entity_spans(written_ref: str) -> list[tuple[int, int]]:
    """[start, end) character spans of entities in a reference written form (rule in the module docstring).

    Tokens are whitespace-separated with edge punctuation (quotes, brackets, , . ; : ! ?) left out of the span. An
    entity token holds a digit or '$', or is an upper-case run of two or more letters and digits ('ZIP', 'MBI'), or
    is a Title-Case word that does not start a sentence ('Quillon', 'March'); the pronoun 'I' and its contractions
    are not names. Consecutive Title-Case entity words form one span."""
    spans: list[tuple[int, int, bool]] = []  # start, end, title-case word
    sentence_start = True
    for m in _TOKEN.finditer(written_ref):
        raw = m.group()
        core = raw.strip(_EDGE_PUNCT)
        if core:
            lead = raw.index(core)
            start, end = m.start() + lead, m.start() + lead + len(core)
            kind = _entity_kind(core, sentence_start)
            if kind is not None:
                title = kind == "title"
                if title and spans and spans[-1][2] and _only_space(written_ref, spans[-1][1], start):
                    spans[-1] = (spans[-1][0], end, True)
                else:
                    spans.append((start, end, title))
        sentence_start = raw.rstrip("\"')]}").endswith(_SENTENCE_END)
    return [(a, b) for a, b, _ in spans]


def _entity_kind(word: str, sentence_start: bool) -> str | None:
    if any(c.isdigit() for c in word) or "$" in word:
        return "number"
    letters = word.replace("-", "").replace("'", "")
    if len(letters) >= 2 and letters.isalnum() and letters.isupper():
        return "caps"
    if word == "I" or word.startswith(("I'", "I\u2019")):
        return None
    if not sentence_start and word[:1].isupper() and word[1:] == word[1:].lower() and word[:1].isalpha():
        return "title"
    return None


def _only_space(text: str, a: int, b: int) -> bool:
    return not text[a:b].strip()


@dataclass(frozen=True)
class _WeightedRef:
    tokens: list[str]
    weights: list[float]
    span_of: list[int | None]  # entity span index of each token, None outside every span
    spans: int  # entity spans that kept at least one token after normalisation


def _weighted_reference(written_ref: str, weight: float) -> _WeightedRef:
    """The reference cut at its entity spans, each piece entity-normalised on its own."""
    tokens: list[str] = []
    weights: list[float] = []
    span_of: list[int | None] = []
    last, kept = 0, 0
    for a, b in entity_spans(written_ref):
        between = entity_normalise(written_ref[last:a]).split()
        tokens += between
        weights += [1.0] * len(between)
        span_of += [None] * len(between)
        inside = entity_normalise(written_ref[a:b]).split()
        if inside:
            tokens += inside
            weights += [weight] * len(inside)
            span_of += [kept] * len(inside)
            kept += 1
        last = b
    tail = entity_normalise(written_ref[last:]).split()
    return _WeightedRef(tokens + tail, weights + [1.0] * len(tail), span_of + [None] * len(tail), kept)


def _align(ref: _WeightedRef, hyp: list[str]) -> tuple[float, set[int]]:
    """Minimum-cost word alignment: a substituted or deleted reference token costs its weight, an inserted
    hypothesis token 1, a match 0. Returns the cost and the entity spans with an error: a span token substituted
    or deleted, or a word inserted between two tokens of the same span. Ties prefer a substitution or match, then
    a deletion, so the result is deterministic."""
    n, m = len(ref.tokens), len(hyp)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = cost[i - 1][0] + ref.weights[i - 1]
    for j in range(1, m + 1):
        cost[0][j] = float(j)
    for i in range(1, n + 1):
        w = ref.weights[i - 1]
        for j in range(1, m + 1):
            diagonal = cost[i - 1][j - 1] + (0.0 if ref.tokens[i - 1] == hyp[j - 1] else w)
            cost[i][j] = min(diagonal, cost[i - 1][j] + w, cost[i][j - 1] + 1.0)
    wrong: set[int | None] = set()
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref.tokens[i - 1] == hyp[j - 1]
            if cost[i][j] == cost[i - 1][j - 1] + (0.0 if same else ref.weights[i - 1]):
                if not same:
                    wrong.add(ref.span_of[i - 1])
                i, j = i - 1, j - 1
                continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + ref.weights[i - 1]:
            wrong.add(ref.span_of[i - 1])
            i -= 1
            continue
        if 0 < i < n and ref.span_of[i - 1] == ref.span_of[i]:
            wrong.add(ref.span_of[i])  # inserted inside one span (None, outside every span, is dropped below)
        j -= 1
    return cost[n][m], {s for s in wrong if s is not None}


def entity_denominators(refs: Sequence[str], weight: float = ENTITY_WEIGHT) -> tuple[float, int]:
    """(total reference weight, entity spans): one unit of ew_wer is 1 / the first, one of eer 1 / the second."""
    parsed = [_weighted_reference(r, weight) for r in refs]
    return sum(sum(p.weights) for p in parsed), sum(p.spans for p in parsed)


def entity_weighted(
    refs: Sequence[str], hyps: Sequence[str], weight: float = ENTITY_WEIGHT
) -> tuple[float, float]:
    """(ew_wer, eer) over the corpus: weighted alignment errors / total reference weight, and entity spans with an
    error / entity spans (0.0 when the references hold no entity)."""
    if len(refs) != len(hyps) or not refs:
        raise ValueError(f"need matching, non-empty reference and hypothesis lists ({len(refs)} vs {len(hyps)})")
    errors = total = 0.0
    wrong_spans = spans = 0
    for r, h in zip(refs, hyps, strict=True):
        ref = _weighted_reference(r, weight)
        if not ref.tokens:
            raise ValueError("a reference is empty after normalisation; the error rate is undefined for it")
        cost, wrong = _align(ref, entity_normalise(h).split())
        errors += cost
        total += sum(ref.weights)
        wrong_spans += len(wrong)
        spans += ref.spans
    return errors / total, (wrong_spans / spans if spans else 0.0)


# ---- additive per-clip counts: a corpus score, or a bootstrap resample's, is their sum ----


@dataclass(frozen=True)
class EditCounts:
    """Every baseline's edit counts for one (reference, hypothesis) pair. Each corpus score above is a ratio of
    sums of these (jiwer's corpus WER and CER are (S + D + I) / (S + D + H) summed over the pairs), so summing them
    over a list of clips gives exactly what the corpus functions give on that list, and a bootstrap resample is a
    sum over the resampled clips."""

    wer_errors: int = 0       # S + D + I, normalised words
    wer_ref: int = 0          # S + D + H, normalised words
    words: int = 0            # normalised reference words (normalised_words: one unit of WER)
    cer_errors: int = 0
    cer_ref: int = 0
    chars: int = 0            # normalised reference characters (normalised_chars: one unit of CER)
    ew_errors: float = 0.0    # weighted alignment cost
    ew_weight: float = 0.0    # total reference weight
    eer_wrong: int = 0        # entity spans with an aligned error
    spans: int = 0
    raw_errors: int = 0
    raw_ref: int = 0

    def plus(self, other: EditCounts) -> EditCounts:
        return EditCounts(*(a + b for a, b in zip(_fields(self), _fields(other), strict=True)))

    def rates(self) -> dict[str, float]:
        """The baselines as score.baseline_scores names them. ValueError for an empty sum."""
        if not self.wer_ref or not self.raw_ref or not self.cer_ref or not self.ew_weight:
            raise ValueError("no reference words: the baselines are undefined over zero clips")
        return {"wer": self.wer_errors / self.wer_ref, "cer": self.cer_errors / self.cer_ref,
                "ew_wer": self.ew_errors / self.ew_weight, "eer": self.eer_wrong / self.spans if self.spans else 0.0,
                "raw_wer": self.raw_errors / self.raw_ref}

    def units(self) -> dict[str, int]:
        """One unit of each gated baseline is 1 / this (as score.baseline_denominators)."""
        return {"wer": self.words, "cer": self.chars, "ew_wer": int(self.ew_weight), "eer": self.spans}


def _fields(counts: EditCounts) -> tuple:
    return tuple(getattr(counts, name) for name in EditCounts.__dataclass_fields__)


def edit_counts(ref: str, hyp: str, weight: float = ENTITY_WEIGHT) -> EditCounts:
    """One pair's counts for every baseline, with the same normalisation and the same refusals (an empty reference)
    as the corpus functions above."""
    norm_ref, norm_hyp = normalise(ref), normalise(hyp)
    if not norm_ref.strip() or not ref.split():
        raise ValueError("a reference is empty after normalisation; the error rate is undefined for it")
    words = jiwer.process_words(norm_ref, norm_hyp)
    chars = jiwer.process_characters(norm_ref, norm_hyp)
    raw = jiwer.process_words(ref, hyp if hyp.strip() else "")
    weighted = _weighted_reference(ref, weight)
    cost, wrong = _align(weighted, entity_normalise(hyp).split())
    return EditCounts(
        wer_errors=words.substitutions + words.deletions + words.insertions,
        wer_ref=words.substitutions + words.deletions + words.hits,
        words=len(norm_ref.split()),
        cer_errors=chars.substitutions + chars.deletions + chars.insertions,
        cer_ref=chars.substitutions + chars.deletions + chars.hits,
        chars=len(norm_ref),
        ew_errors=cost,
        ew_weight=sum(weighted.weights),
        eer_wrong=len(wrong),
        spans=weighted.spans,
        raw_errors=raw.substitutions + raw.deletions + raw.insertions,
        raw_ref=raw.substitutions + raw.deletions + raw.hits,
    )
