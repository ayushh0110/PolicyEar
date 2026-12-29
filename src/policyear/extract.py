"""Slot extraction from a transcript (checker side).

Input is what a production agent has: the transcript of the caller's turn, the slot types the agent asked
for in that turn (dialogue state, public), and context it already holds (policy state, carrier). Never the
true values, never the template.

How a turn is read, in this order, each step taking the tokens it uses so no span fills two slots:
1. dob: the date nearest after a birth cue, else the first date.
2. The digit-type slots (DIGIT_TYPES) from ID runs: maximal runs of ID pieces (digit words, numerals, spelled
   letters, NATO words, 'double X') separated only by spaces, commas, hyphens or periods, leaving out dates taken in
   step 1 and money. Each asked type is matched to at most one run by shape (length; letters or none; for a policy
   number the letter/digit pattern of the carrier's format), a cue word just before a run breaking near ties; the
   assignment with the lowest total cost wins, and a type with no run of tolerable cost is missing.
3. deductible and amount from the remaining number phrases.
4. carrier: the catalogue name the turn says, as the agent would write it (normalize.match_carrier).

Digit groups a recogniser splits: inside one run, numerals
separated by a comma, hyphen, period or space form one digit string, and 'double'/'triple' before a numeral repeats
its first digit. Every such join is reported per slot type (Extraction.joins) so the bench can say how often a value
depended on it. Digit words read one at a time are not joins, and a money amount is never part of a run. A sentence
break ('. ') between two numerals joins too ('Double 280. Double 679.' is one policy number) and is counted as
'space', the bench line says 'space or sentence break'; it can also glue the next sentence's numeral onto a value
('02139. 2 cars' reads 021392), which no template says but a recogniser could.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import cache

from policyear.catalogue import load_catalogue
from policyear.normalize import (
    CENT_WORDS,
    DOLLAR_WORDS,
    DateReading,
    Phrase,
    Piece,
    Token,
    dates,
    id_piece,
    in_date_context,
    interjection_oh,
    levenshtein,
    match_carrier,
    number_phrases,
    tokens,
)
from policyear.slots import SLOT_TYPES
from policyear.validators import validate

SUPPORTED_TYPES: tuple[str, ...] = SLOT_TYPES
DIGIT_TYPES: tuple[str, ...] = ("zip", "policy_number", "vin", "mbi")
JOIN_KINDS: tuple[str, ...] = ("comma", "decimal", "hyphen", "repeat", "space")
CUES = {
    "zip": frozenset({"zip", "zipcode", "postal"}),
    "vin": frozenset({"vin", "vehicle"}),
    "mbi": frozenset({"medicare", "mbi", "beneficiary"}),
    "policy_number": frozenset({"policy"}),
    "dob": frozenset({"birth", "born", "birthday", "dob"}),
    "deductible": frozenset({"deductible", "deductibles", "deductable"}),
    "amount": frozenset({"pay", "paying", "payment", "owe", "balance", "amount"}),
}
LENGTHS = {"zip": 5, "vin": 17, "mbi": 11}
# Shape costs are in characters (one per character of length or pattern difference). A cue word at most CUE_REACH
# tokens before a run, with no other run between, takes CUE_BONUS off; a type whose best run costs more than
# MISSING_COST is reported missing rather than filled with something unlike it.
CUE_BONUS = 1.5
CUE_REACH = 8
MISSING_COST = 6.0
NO_LETTERS_COST = 2.0  # a VIN or MBI read with no letter at all
_SEPARATOR = re.compile(r"[\s,.\-]*")
_BARE_NUMERAL = re.compile(r"[\d,.]+")


@dataclass(frozen=True)
class Extraction:
    values: dict[str, str | None]  # exactly what extract_slots returns
    joins: dict[str, tuple[str, ...]]  # slot type -> sorted distinct JOIN_KINDS its value needed; absent when none


@dataclass(frozen=True)
class IdRun:
    first: int  # token span
    last: int
    chars: str
    joins: tuple[str, ...]
    after_article: bool  # a lone 'a' right before it was left out as an article

    @property
    def letters(self) -> bool:
        return any(c.isalpha() for c in self.chars)


def extract_slots(transcript: str, asked: Sequence[str], context: Mapping[str, str]) -> dict[str, str | None]:
    """One canonical value (see slots.py) or None per asked slot type. Keys are exactly the asked types."""
    return extract_slots_detailed(transcript, asked, context).values


def extract_slots_detailed(transcript: str, asked: Sequence[str], context: Mapping[str, str]) -> Extraction:
    """extract_slots, with the digit-group joins each digit-type value needed."""
    toks = tokens(transcript)
    values: dict[str, str | None] = dict.fromkeys(asked)
    joins: dict[str, tuple[str, ...]] = {}
    taken: set[int] = set()
    if "dob" in asked:
        reading = _pick_after_cue(dates(toks), toks, CUES["dob"])
        if reading is not None:
            values["dob"] = reading.value.isoformat()
            taken.update(range(reading.first, reading.last + 1))
    phrases = number_phrases(toks)
    digit_slots = [s for s in DIGIT_TYPES if s in asked]
    if digit_slots:
        runs = id_runs(toks, taken | _money_tokens(toks, phrases))
        for slot, run in _assign(digit_slots, runs, toks, context).items():
            values[slot] = run.chars
            if run.joins:
                joins[slot] = run.joins
            taken.update(range(run.first, run.last + 1))
    free = [p for p in phrases if not taken & set(range(p.first, p.last + 1))]
    if "deductible" in asked:
        values["deductible"] = _deductible(toks, free)
    if "amount" in asked:
        values["amount"] = _amount(toks, free)
    if "carrier" in asked:
        values["carrier"] = match_carrier(transcript, load_catalogue().carrier_names())
    return Extraction(values, joins)


# ---- ID runs ----


def id_runs(toks: Sequence[Token], excluded: set[int]) -> list[IdRun]:
    """Maximal runs of ID pieces over tokens not in `excluded`, separated only by spaces, commas, hyphens or
    periods. A lone 'a' is a letter only between two pieces or before a spelled letter; a capitalised word is
    letters only next to another piece, and never extends a run that already reads as a whole valid VIN or MBI
    ('1HGCM82633A004352 THANKS')."""
    runs: list[IdRun] = []
    k = 0
    while k < len(toks):
        pieces: list[tuple[int, Piece]] = []
        j = k
        while j < len(toks):
            piece = id_piece(toks, j)
            if piece is None or excluded & set(range(j, j + piece.width)):
                break
            if pieces and (not _SEPARATOR.fullmatch(toks[j].gap) or interjection_oh(toks, j)):
                break
            if piece.caps_word and _complete_id(pieces):
                break
            pieces.append((j, piece))
            j += piece.width
        if not pieces:
            k += 1
            continue
        run = _finish(toks, pieces)
        if run is not None:
            runs.append(run)
        k = j
    return runs


def _complete_id(pieces: list[tuple[int, Piece]]) -> bool:
    """The pieces so far, a leading article left out, pass the VIN or MBI check."""
    if pieces and pieces[0][1].article:
        pieces = pieces[1:]
    chars = "".join(p.chars for _, p in pieces)
    return bool(chars) and (validate("vin", chars) or validate("mbi", chars))


def _finish(toks: Sequence[Token], pieces: list[tuple[int, Piece]]) -> IdRun | None:
    after_article = False
    while pieces and pieces[0][1].article and not (len(pieces) > 1 and _spelled_letter(pieces[1][1])):
        pieces = pieces[1:]
        after_article = True
    while pieces and pieces[-1][1].article:
        pieces = pieces[:-1]
    if not pieces or (len(pieces) == 1 and pieces[0][1].caps_word):
        return None
    kinds: set[str] = set()
    for (_, prev), (j, piece) in itertools.pairwise(pieces):
        if prev.numeral and piece.numeral:
            kinds.add(_gap_kind(toks[j].gap))
    for _, piece in pieces:
        kinds.update(piece.joins)
    last_index, last_piece = pieces[-1]
    return IdRun(
        first=pieces[0][0],
        last=last_index + last_piece.width - 1,
        chars="".join(p.chars for _, p in pieces),
        joins=tuple(sorted(kinds)),
        after_article=after_article,
    )


def _spelled_letter(piece: Piece) -> bool:
    return piece.letters and not piece.article and not piece.numeral and piece.chars[:1].isalpha()


def _gap_kind(gap: str) -> str:
    """The join kind between two numerals: comma, hyphen, decimal (a period with no space: '021.39'), else space
    (whitespace, or a sentence's period and a space)."""
    if "," in gap:
        return "comma"
    if "-" in gap:
        return "hyphen"
    if "." in gap and not any(c.isspace() for c in gap):
        return "decimal"
    return "space"


def _money_tokens(toks: Sequence[Token], phrases: Sequence[Phrase]) -> set[int]:
    """Tokens of an amount: '$' numerals, 'dollars' / 'cents', phrases said as money, and amounts in number words
    ('five hundred'). A bare numeral is not money here: '021.39' may be a split ZIP, and the dollar sign or the
    word is what makes it an amount."""
    out = {k for k, t in enumerate(toks) if t.text.startswith("$") or t.text in DOLLAR_WORDS or t.text in CENT_WORDS}
    for p in phrases:
        in_words = not all(_BARE_NUMERAL.fullmatch(w) for w in p.words)
        if p.money or (p.amount is not None and p.digits is None and in_words):
            out.update(range(p.first, p.last + 1))
    return out


# ---- assigning runs to the digit-type slots ----


@dataclass(frozen=True)
class _Candidate:
    run: int  # index into the runs
    reading: IdRun
    cost: float


def _assign(slots: Sequence[str], runs: Sequence[IdRun], toks: Sequence[Token],
            context: Mapping[str, str]) -> dict[str, IdRun]:
    """The lowest-cost way to give each slot type at most one run, no run to two types; ties go to the earliest
    runs."""
    options: list[list[_Candidate | None]] = []
    for slot in slots:
        found: list[_Candidate | None] = [None]
        for index, run in enumerate(runs):
            for reading in _readings(slot, run):
                cost = _shape_cost(slot, reading.chars, context)
                if cost is None:
                    continue
                cost -= CUE_BONUS if _cued(slot, index, runs, toks) else 0.0
                if cost <= MISSING_COST:
                    found.append(_Candidate(index, reading, cost))
        options.append(found)
    best: tuple[float, tuple[float, ...]] | None = None
    chosen: dict[str, IdRun] = {}
    for combo in itertools.product(*options):
        used = [c.run for c in combo if c is not None]
        if len(used) != len(set(used)):
            continue
        total = sum(MISSING_COST if c is None else c.cost for c in combo)
        key = (total, tuple(float("inf") if c is None else c.reading.first for c in combo))
        if best is None or key < best:
            best = key
            chosen = {slot: c.reading for slot, c in zip(slots, combo, strict=True) if c is not None}
    return chosen


def _readings(slot: str, run: IdRun) -> list[IdRun]:
    """The run, and for a policy number also the run with the lone 'a' before it read as the letter A (whether
    that fits the carrier's format better is for the shape cost to say)."""
    if slot == "policy_number" and run.after_article:
        return [run, replace(run, first=run.first - 1, chars="A" + run.chars)]
    return [run]


def _shape_cost(slot: str, chars: str, context: Mapping[str, str]) -> float | None:
    has_letters = any(c.isalpha() for c in chars)
    if slot == "zip":
        return None if has_letters else float(abs(len(chars) - LENGTHS["zip"]))
    if slot in ("vin", "mbi"):
        return abs(len(chars) - LENGTHS[slot]) + (0.0 if has_letters else NO_LETTERS_COST)
    pattern = _classes(chars)
    return float(min(levenshtein(pattern, f) for f in _policy_patterns(context.get("carrier"))))


def _classes(chars: str) -> str:
    return "".join("L" if c.isalpha() else "D" for c in chars)


_FORMAT_PIECE = re.compile(r"(\\d|\[[^\]]+\]|[A-Z])(?:\{(\d+)\})?")


@cache
def _policy_patterns(carrier: str | None) -> tuple[str, ...]:
    """Letter/digit patterns ('LLLDDDDDDD') of the carrier's policy format, or of every format when no carrier is
    known."""
    formats = [c.policy_format for c in load_catalogue().carriers if carrier is None or c.name == carrier]
    patterns = []
    for fmt in formats:
        out, pos = [], 0
        while pos < len(fmt):
            m = _FORMAT_PIECE.match(fmt, pos)
            if m is None:
                raise ValueError(f"unsupported policy format {fmt!r}")
            out.append(("D" if m.group(1) == "\\d" else "L") * int(m.group(2) or 1))
            pos = m.end()
        patterns.append("".join(out))
    return tuple(patterns) or ("D" * 10,)


def _cued(slot: str, index: int, runs: Sequence[IdRun], toks: Sequence[Token]) -> bool:
    start = runs[index].first
    previous_end = runs[index - 1].last if index > 0 else -1
    reach = range(max(previous_end + 1, start - CUE_REACH), start)
    return any(toks[k].text in CUES[slot] for k in reach)


# ---- dates, amounts ----


def _pick_after_cue(readings: Sequence[DateReading], toks: Sequence[Token], cues: frozenset[str]) -> DateReading | None:
    """The date nearest after a cue word, else the first; None when there are none."""
    if not readings:
        return None
    marks = [k for k, t in enumerate(toks) if t.text in cues]
    after = [(r.first - max(k for k in marks if k < r.first), i) for i, r in enumerate(readings)
             if any(k < r.first for k in marks)]
    return readings[min(after)[1]] if after else readings[0]


def _deductible(toks: Sequence[Token], phrases: Sequence[Phrase]) -> str | None:
    """The amount nearest a deductible cue (either side), else the first; dates and multi-word digit strings are
    not amounts. Canonical whole dollars ('1250'); an amount with cents keeps them and fails the check."""
    chosen = _nearest_amount(toks, phrases, CUES["deductible"], prefer_money=False)
    if chosen is None or chosen.amount is None:
        return None
    return _whole_dollars(chosen.amount)


def _amount(toks: Sequence[Token], phrases: Sequence[Phrase]) -> str | None:
    """A payment: amounts said as money ('$', 'dollars', 'cents') first, then the one nearest a payment cue, else
    the first. Canonical two decimals ('184.20')."""
    chosen = _nearest_amount(toks, phrases, CUES["amount"], prefer_money=True)
    if chosen is None or chosen.amount is None:
        return None
    return f"{chosen.amount:.2f}"


def _nearest_amount(toks: Sequence[Token], phrases: Sequence[Phrase], cues: frozenset[str],
                    prefer_money: bool) -> Phrase | None:
    candidates = [
        p for p in phrases
        if p.amount is not None and not in_date_context(toks, p, phrases)
        and not (p.digits is not None and len(p.words) > 1)
    ]
    if prefer_money and any(p.money for p in candidates):
        candidates = [p for p in candidates if p.money]
    if not candidates:
        return None
    marks = [k for k, t in enumerate(toks) if t.text in cues]
    if not marks:
        return candidates[0]
    return min(candidates, key=lambda p: min(min(abs(p.first - k), abs(p.last - k)) for k in marks))


def _whole_dollars(amount: Decimal) -> str:
    return str(int(amount)) if amount == amount.to_integral_value() else f"{amount:.2f}"
