"""Spoken-form normaliser (checker side): transcript text -> canonical pieces.

Independent of the generator: never imports the generator modules and never reads the utterance bank. Handles
both spoken forms (what a TTS input or PocketSphinx gives) and written forms (what Whisper gives), because the
checker sees whatever the STT wrote. It reports what the text says; it never repairs a value toward a plausible
one.

Layers: tokens; number phrases (runs of number words and numerals, read as a digit string or an amount); ID pieces
(what one token, or 'double X' / 'X as in <word>', contributes to a spelled ID); dates; carrier names.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

# Two-digit years: yy <= PIVOT_YY means 20yy, otherwise 19yy.
PIVOT_YY = 26


def _words(text: str) -> list[str]:
    return text.split()


UNITS = {w: i for i, w in enumerate(_words("zero one two three four five six seven eight nine"))}
TEENS = {
    w: 10 + i
    for i, w in enumerate(_words("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"))
}
TENS = {w: 10 * (i + 2) for i, w in enumerate(_words("twenty thirty forty fifty sixty seventy eighty ninety"))}
SCALES = {"hundred": 100, "thousand": 1000}
REPEATS = {"double": 2, "triple": 3}
DOLLAR_WORDS = frozenset({"dollar", "dollars", "bucks"})
CENT_WORDS = frozenset({"cent", "cents"})
MONTH_NUMBERS = {
    w: i + 1
    for i, w in enumerate(
        _words("january february march april may june july august september october november december")
    )
}
MONTHS = frozenset(MONTH_NUMBERS)
ORDINAL_VALUES = {
    w: i + 1
    for i, w in enumerate(_words(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
        "fifteenth sixteenth seventeenth eighteenth nineteenth"
    ))
} | {"twentieth": 20, "thirtieth": 30}
ORDINAL_WORDS = frozenset(ORDINAL_VALUES)
NATO_LETTERS = {
    w: w[0].upper()
    for w in _words(
        "alpha alfa bravo charlie delta echo foxtrot golf hotel india juliet juliett juliette kilo lima mike "
        "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
    )
}
NATO = frozenset(NATO_LETTERS)
# "one" after these words is a pronoun ("a good one", "that one"), not a number.
PRONOUN_ONE_AFTER = frozenset(_words("good the this that which another each every no new old same other"))
# Words a recogniser writes in capitals that are never letters of an ID (cue words, fillers, greetings).
CAPS_NOT_LETTERS = frozenset(_words("vin zip mbi id ok um uh ah oh hi hm er pin dob ssn am pm us tv usa ii iii"))

_TOKEN = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?(?![a-z0-9])|[a-z0-9]+(?:'[a-z]+)?")
_ORDINAL_NUMERAL = re.compile(r"(\d+)(st|nd|rd|th)")
_PLAIN_DIGITS = re.compile(r"\d+")
_MONEY_NUMERAL = re.compile(r"\$?\d+(,\d{3})*(\.\d+)?")
_ID_NUMERAL = re.compile(r"\d+(?:[,.]\d+)*")


@dataclass(frozen=True)
class Token:
    text: str  # lower-case
    start: int  # character offsets in the original text
    end: int
    gap: str  # the characters between the previous token and this one
    caps: bool = False  # written all in capitals in the original text (at least two letters)
    capitalised: bool = False  # its first letter is a capital in the original text


def tokens(text: str) -> list[Token]:
    """Lower-case word and numeral tokens with their offsets. "x-ray" is one token, "xray"."""
    original = re.sub(r"\b([xX])-([rR][aA][yY])\b", r"\1\2", text)
    lowered = original.lower()
    out: list[Token] = []
    previous_end = 0
    for m in _TOKEN.finditer(lowered):
        word = original[m.start() : m.end()]
        caps = word.isalpha() and len(word) > 1 and word.isupper()
        out.append(Token(m.group(), m.start(), m.end(), lowered[previous_end : m.start()], caps, word[:1].isupper()))
        previous_end = m.end()
    return out


_SENTENCE_BREAK = re.compile(r"[.?!]\s")


def interjection_oh(toks: Sequence[Token], k: int) -> bool:
    """Token k is 'oh' (or 'o') opening a sentence as an interjection, not a zero: the gap before it holds a sentence
    break and it is written capitalised or followed by a comma or period ('... 02139. Oh, and thanks'). A digit run,
    a number phrase and a digit-word date end before it."""
    if toks[k].text not in ("oh", "o") or not _SENTENCE_BREAK.search(toks[k].gap):
        return False
    followed = k + 1 >= len(toks) or toks[k + 1].gap[:1] in (",", ".")
    return toks[k].capitalised or followed


def _is_numeral(t: str) -> bool:
    return bool(_MONEY_NUMERAL.fullmatch(t))


def _is_number_word(t: str) -> bool:
    return t in UNITS or t in TEENS or t in TENS or t in SCALES


# ---- number phrases ----


@dataclass(frozen=True)
class Phrase:
    """A maximal run of number tokens: digit words, 'oh', 'double'/'triple', teens, tens, 'hundred', 'thousand',
    numerals, and the connectors 'a' (before a scale), 'and', 'dollars' and 'cents' between them."""

    first: int  # token index of its first token
    last: int  # token index of its last token
    words: tuple[str, ...]
    digits: str | None  # the digit string when every token reads one digit at a time ("zero two one", "02139")
    amount: Decimal | None  # the money or cardinal value when the phrase reads as one; None when ambiguous

    @property
    def money(self) -> bool:
        """Says it is money: a '$' numeral, or 'dollars' / 'cents'."""
        return any(w.startswith("$") or w in DOLLAR_WORDS or w in CENT_WORDS for w in self.words)


def number_phrases(toks: Sequence[Token]) -> list[Phrase]:
    phrases = []
    i = 0
    while i < len(toks):
        j = _phrase_end(toks, i)
        if j > i:
            words = tuple(t.text for t in toks[i:j])
            if _is_number(words, toks, i):
                phrases.append(Phrase(i, j - 1, words, _digits(words), _amount(words)))
            i = j
        else:
            i += 1
    return phrases


def _starts_number(toks: Sequence[Token], i: int) -> bool:
    t = toks[i].text
    nxt = toks[i + 1].text if i + 1 < len(toks) else ""
    if _is_numeral(t) or _is_number_word(t) or t == "oh":
        return True
    if t in REPEATS:
        return nxt in UNITS or nxt == "oh"
    return t == "a" and nxt in SCALES


def _phrase_end(toks: Sequence[Token], i: int) -> int:
    """Index just past the phrase that starts at i (i itself when no phrase starts there)."""
    if not _starts_number(toks, i):
        return i
    j = i + 1
    while j < len(toks):
        t = toks[j].text
        nxt = toks[j + 1].text if j + 1 < len(toks) else ""
        both_numerals = _is_numeral(t) and _is_numeral(toks[j - 1].text)
        if both_numerals and toks[j].gap.strip():
            break  # "March 3, 1958": a comma between two numerals ends the phrase
        after = toks[j + 2].text if j + 2 < len(toks) else ""
        cents_follow = _is_numeral(nxt) and after in CENT_WORDS  # "$184 and 20 cents"
        connector = t in DOLLAR_WORDS or t in CENT_WORDS or (t == "and" and (_is_number_word(nxt) or cents_follow))
        if interjection_oh(toks, j):
            break
        if _starts_number(toks, j) or connector:
            j += 1
        else:
            break
    return j


def _is_number(words: tuple[str, ...], toks: Sequence[Token], first: int) -> bool:
    values = [w for w in words if w not in DOLLAR_WORDS and w not in CENT_WORDS and w not in ("and", "a")]
    if not values or values == ["oh"]:
        return False
    previous = toks[first - 1].text if first > 0 else ""
    return not (words == ("one",) and previous in PRONOUN_ONE_AFTER)


def _digits(words: tuple[str, ...]) -> str | None:
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in UNITS:
            out.append(str(UNITS[w]))
        elif w == "oh":
            out.append("0")
        elif w in REPEATS and i + 1 < len(words) and (words[i + 1] in UNITS or words[i + 1] == "oh"):
            out.append(("0" if words[i + 1] == "oh" else str(UNITS[words[i + 1]])) * REPEATS[w])
            i += 1
        elif _PLAIN_DIGITS.fullmatch(w):
            out.append(w)
        else:
            return None
        i += 1
    return "".join(out)


def _below_hundred(words: Sequence[str], i: int) -> tuple[int, int] | None:
    """(value, next index) for one number under 100 starting at i: 'seven', 'fifteen', 'forty', 'forty two'."""
    if i >= len(words):
        return None
    w = words[i]
    if w in UNITS:
        return UNITS[w], i + 1
    if w in TEENS:
        return TEENS[w], i + 1
    if w in TENS:
        if i + 1 < len(words) and words[i + 1] in UNITS and UNITS[words[i + 1]] > 0:
            return TENS[w] + UNITS[words[i + 1]], i + 2
        return TENS[w], i + 1
    return None


def _skip_and(words: Sequence[str], i: int) -> int:
    return i + 1 if i < len(words) and words[i] == "and" else i


def _cardinal(words: Sequence[str], i: int) -> tuple[int, int, bool] | None:
    """One cardinal starting at i: (value, next index, simple), simple meaning a bare number under 100.
    Covers 'two hundred and fifty', 'fifteen hundred', 'twenty five hundred', 'a thousand',
    'one thousand two hundred fifty'."""
    first = _below_hundred(words, i)
    if first is None:
        if i + 1 < len(words) and words[i] == "a" and words[i + 1] in SCALES:
            first = (1, i + 1)
        else:
            return None
    value, j = first
    simple = True
    if j < len(words) and words[j] == "hundred":
        value, j, simple = value * 100, j + 1, False
        rest = _below_hundred(words, _skip_and(words, j))
        if rest is not None and rest[0] > 0:
            value, j = value + rest[0], rest[1]
    if j < len(words) and words[j] == "thousand":
        value, j, simple = value * 1000, j + 1, False
        more = _below_hundred(words, _skip_and(words, j))
        if more is not None and more[1] < len(words) and words[more[1]] == "hundred":
            value, j = value + more[0] * 100, more[1] + 1
            rest = _below_hundred(words, _skip_and(words, j))
            if rest is not None and rest[0] > 0:
                value, j = value + rest[0], rest[1]
        elif more is not None and more[0] > 0:
            value, j = value + more[0], more[1]
    return value, j, simple


def _words_value(words: Sequence[str]) -> int | None:
    """A whole number said in words: one cardinal, or the paired form ('twelve fifty' = 1250, 'seven fifty' = 750).
    Anything else ('one eighty four twenty', digit strings) is ambiguous: None."""
    groups = []
    i = 0
    while i < len(words):
        parsed = _cardinal(words, i)
        if parsed is None:
            return None
        groups.append(parsed)
        i = parsed[1]
    if len(groups) == 1:
        return groups[0][0]
    if len(groups) == 2:
        (high, _, high_simple), (low, _, low_simple) = groups
        if high_simple and low_simple and 1 <= high <= 99 and 10 <= low <= 99:
            return high * 100 + low
    return None


def _part_value(words: Sequence[str]) -> Decimal | None:
    """The dollars or the cents part of an amount: one numeral ('$2,800', '20') or a number in words."""
    if len(words) == 1 and _is_numeral(words[0]):
        raw = words[0].lstrip("$").replace(",", "")
        if len(raw) > 1 and raw.startswith("0") and "." not in raw:
            return None  # "02139" is a digit string, not money
        return Decimal(raw)
    if any(_is_numeral(w) for w in words):
        return None
    value = _words_value(words)
    return None if value is None else Decimal(value)


def _amount(words: tuple[str, ...]) -> Decimal | None:
    """'$1,250', 'fifteen hundred', 'one hundred twenty five dollars and fifty cents', '$2,800 and one cent'.
    None when the phrase does not read as exactly one amount."""
    dollar_at = next((k for k, w in enumerate(words) if w in DOLLAR_WORDS), None)
    cent_at = next((k for k, w in enumerate(words) if w in CENT_WORDS), None)
    if cent_at is not None and cent_at != len(words) - 1:
        return None
    if cent_at is None and dollar_at is not None and dollar_at != len(words) - 1:
        return None
    if cent_at is None:
        return _part_value(words[:dollar_at] if dollar_at is not None else words)
    # With cents: [dollars part] [dollar word] ['and'] cents part 'cents'.
    head = list(words[:cent_at])
    if dollar_at is not None:
        dollars_words, cents_words = head[:dollar_at], head[dollar_at + 1 :]
    else:
        split = next((k for k, w in enumerate(head) if w == "and"), None)
        dollars_words, cents_words = (head[:split], head[split:]) if split is not None else ([], head)
    cents_words = [w for w in cents_words if w != "and"]
    if not cents_words:
        return None
    cents = _part_value(cents_words)
    if cents is None or cents > 99 or cents != cents.to_integral_value():
        return None
    total = cents / 100
    if dollars_words:
        dollars = _part_value(dollars_words)
        if dollars is None:
            return None
        total += dollars
    return total


def spoken_amount(text: str) -> Decimal | None:
    """A dollar amount in text: 'twelve fifty' -> 1250, 'fifteen hundred' -> 1500, '$1,250' -> 1250,
    'one hundred twenty five dollars and fifty cents' -> 125.50. None when there is no amount, or more than one."""
    toks = tokens(text)
    amounts = [p.amount for p in number_phrases(toks) if p.amount is not None]
    return amounts[0] if len(amounts) == 1 else None


def in_date_context(toks: Sequence[Token], phrase: Phrase, phrases: Sequence[Phrase]) -> bool:
    """True when a month name or an ordinal sits just before the phrase, or the phrase right before it (with only
    punctuation between) is itself in date context: 'March third nineteen fifty eight', 'March 3, 1958'."""
    if phrase.first == 0:
        return False
    previous = toks[phrase.first - 1].text
    if previous in MONTHS or previous in ORDINAL_WORDS or _ORDINAL_NUMERAL.fullmatch(previous):
        return True
    before = [p for p in phrases if p.last == phrase.first - 1]
    return bool(before) and in_date_context(toks, before[0], phrases)


# ---- ID pieces: what tokens contribute to a spelled ID ----


@dataclass(frozen=True)
class Piece:
    """What one token (or 'double X', 'X as in <word>') contributes to a spelled ID."""

    chars: str  # upper-case letters and digits; 'oh' and the letter O read as 0 (no slot alphabet has O)
    width: int  # tokens it spans
    numeral: bool = False  # digits written as a numeral: joins are counted only between two numerals
    letters: bool = False  # contributes a letter
    joins: tuple[str, ...] = ()  # join kinds inside the piece: 'comma'/'decimal' in one numeral, 'repeat'
    article: bool = False  # a lone 'a': a letter only where id_runs says so
    caps_word: bool = False  # a capitalised word read as letters: only next to another piece


def id_piece(toks: Sequence[Token], k: int) -> Piece | None:
    """The ID piece that starts at token k, or None."""
    t = toks[k].text
    nxt = toks[k + 1].text if k + 1 < len(toks) else ""
    if t in UNITS:
        if t == "one" and k > 0 and toks[k - 1].text in PRONOUN_ONE_AFTER:
            return None
        return Piece(str(UNITS[t]), 1)
    if t in ("oh", "o"):
        return Piece("0", 1)
    if t in REPEATS and k + 1 < len(toks):
        inner = id_piece(toks, k + 1)
        if inner is None or not inner.chars.isdigit() or inner.width != 1 or toks[k + 1].text in REPEATS:
            return None
        if inner.numeral:
            return Piece(inner.chars[0] * REPEATS[t] + inner.chars[1:], 2, True, False, ("repeat", *inner.joins))
        return Piece(inner.chars * REPEATS[t], 2)
    if _ID_NUMERAL.fullmatch(t):
        if nxt in DOLLAR_WORDS or nxt in CENT_WORDS:
            return None
        marks = tuple(kind for mark, kind in ((",", "comma"), (".", "decimal")) if mark in t)
        return Piece(re.sub(r"\D", "", t), 1, True, False, marks)
    if len(t) == 1 and t.isalpha() and k + 3 < len(toks) and nxt == "as" and toks[k + 2].text == "in":
        return Piece(t.upper(), 4, letters=True)
    if t == "a":
        return Piece("A", 1, letters=True, article=True)
    if len(t) == 1 and t.isalpha() and t != "i":
        return Piece(t.upper(), 1, letters=True)
    if t in NATO_LETTERS:
        return Piece(NATO_LETTERS[t], 1, letters=True)
    if _mixed(t):
        return Piece(_mixed_chars(t), 1, letters=True)
    if toks[k].caps and t not in CAPS_NOT_LETTERS:  # any length ('JHMJOX'); id_runs drops one standing alone
        return Piece(t.upper().replace("O", "0"), 1, letters=True, caps_word=True)
    return None


def _mixed(t: str) -> bool:
    return any(c.isdigit() for c in t) and any(c.isalpha() for c in t) and not _ORDINAL_NUMERAL.fullmatch(t)


def _mixed_chars(t: str) -> str:
    """'1hgcm' -> '1HGCM'; a letter run that is a NATO word reads as its letter ('9tango' -> '9T')."""
    out = []
    for run in re.findall(r"[a-z]+|\d+", t):
        if run.isalpha() and run in NATO_LETTERS:
            out.append(NATO_LETTERS[run])
        else:
            out.append(run.upper().replace("O", "0"))
    return "".join(out)


def spoken_alnum(text: str) -> str:
    """Letters and digits spoken or written in text, as one upper-case run.

    Digit words and 'oh' -> digits, 'double X' / 'triple X' -> repeats, single letters, NATO words and
    'X as in <word>' -> the letter; numerals and letter runs pass through; spaces, commas, dashes dropped.
    """
    toks = tokens(text)
    out = []
    k = 0
    while k < len(toks):
        piece = id_piece(toks, k)
        if piece is None:
            out.append(re.sub(r"[^A-Z0-9]", "", toks[k].text.upper()))
            k += 1
        else:
            out.append(piece.chars)
            k += piece.width
    return "".join(out)


# ---- dates ----


@dataclass(frozen=True)
class DateReading:
    value: date
    first: int  # token span
    last: int


def _day_words(toks: Sequence[Token], i: int) -> tuple[int, int] | None:
    """(day, next index) at i: 'third', 'twenty second', '3rd', '3', 'three', 'twenty one'."""
    if i >= len(toks):
        return None
    t = toks[i].text
    nxt = toks[i + 1].text if i + 1 < len(toks) else ""
    if t in ORDINAL_VALUES:
        return ORDINAL_VALUES[t], i + 1
    if t in ("twenty", "thirty") and nxt in ORDINAL_VALUES and ORDINAL_VALUES[nxt] < 10:
        return TENS[t] + ORDINAL_VALUES[nxt], i + 2
    m = _ORDINAL_NUMERAL.fullmatch(t)
    if m:
        return int(m.group(1)), i + 1
    if _PLAIN_DIGITS.fullmatch(t) and len(t) <= 2:
        return int(t), i + 1
    if t in TENS and nxt in UNITS and not toks[i + 1].gap.strip():  # 'twenty one'; 'twenty, one ...' is 20
        return TENS[t] + UNITS[nxt], i + 2
    parsed = _below_hundred([t], 0)
    if parsed is not None and parsed[0] > 0:
        return parsed[0], i + 1
    return None


def _two_digit_words(words: Sequence[str], i: int) -> tuple[int, int] | None:
    """A number said as two digits: 'oh five' / 'zero five' -> 5, or a cardinal from 10 to 99."""
    if i + 1 < len(words) and words[i] in ("oh", "zero") and words[i + 1] in UNITS:
        return UNITS[words[i + 1]], i + 2
    parsed = _below_hundred(words, i)
    if parsed is not None and parsed[0] >= 10:
        return parsed
    return None


def _year(toks: Sequence[Token], i: int, pivot_yy: int, full_only: bool = False) -> tuple[int, int] | None:
    """(year, next index) at i: '1958', '58' (pivot), 'two thousand five', 'nineteen fifty eight', 'nineteen oh
    five', 'one thousand nine hundred fifty eight', and with full_only False also 'fifty eight', 'oh five'."""
    if i >= len(toks):
        return None
    words = [t.text for t in toks]
    t = words[i]
    if _PLAIN_DIGITS.fullmatch(t):
        if len(t) == 4:
            return int(t), i + 1
        if len(t) == 2 and not full_only:
            return _pivot(int(t), pivot_yy), i + 1
        return None
    if t == "two" and i + 1 < len(words) and words[i + 1] == "thousand":
        j = _skip_and(words, i + 2)
        if j < len(words) and words[j] in UNITS and words[j] != "zero":
            return 2000 + UNITS[words[j]], j + 1
        parsed = _below_hundred(words, j)
        if parsed is not None and parsed[0] >= 10:
            return 2000 + parsed[0], parsed[1]
        return 2000, i + 2
    spelled = _digit_word_run(toks, i)
    if len(spelled) == 4:  # one nine five eight
        return int(spelled), i + 4
    cardinal = _cardinal(words, i)
    if cardinal is not None and 1900 <= cardinal[0] <= 2099:
        return cardinal[0], cardinal[1]
    century = {"nineteen": 19, "twenty": 20}.get(t)
    if century is not None:
        rest = _two_digit_words(words, i + 1)
        if rest is not None:
            return century * 100 + rest[0], rest[1]
        if i + 1 < len(words) and words[i + 1] == "hundred":
            return century * 100, i + 2
    if full_only:
        return None
    short = _two_digit_words(words, i)
    if short is not None:
        return _pivot(short[0], pivot_yy), short[1]
    return None


def _pivot(yy: int, pivot_yy: int) -> int:
    return 2000 + yy if yy <= pivot_yy else 1900 + yy


def _make(year: int, month: int, day: int, first: int, last: int) -> DateReading | None:
    try:
        return DateReading(date(year, month, day), first, last)
    except ValueError:
        return None


def _date_at(toks: Sequence[Token], i: int, pivot_yy: int) -> DateReading | None:
    """A date starting at token i, in any of the forms spoken_date lists."""
    words = [t.text for t in toks]
    t = words[i]
    if t in MONTH_NUMBERS:  # March third nineteen fifty eight; March 3, 1958; May 4th 2005
        day = _day_words(toks, i + 1)
        if day is not None:
            year = _year(toks, day[1], pivot_yy)
            if year is not None:
                return _make(year[0], MONTH_NUMBERS[t], day[0], i, year[1] - 1)
    start = i + 1 if t == "the" else i  # the third of March, fifty eight
    day = _day_words(toks, start)
    if day is not None and day[1] + 1 < len(words) and words[day[1]] == "of" and words[day[1] + 1] in MONTH_NUMBERS:
        year = _year(toks, day[1] + 2, pivot_yy)
        if year is not None:
            return _make(year[0], MONTH_NUMBERS[words[day[1] + 1]], day[0], i, year[1] - 1)
    return _numeric_date(toks, i, pivot_yy)


def _number_group(toks: Sequence[Token], i: int, stop_at_gap: str) -> tuple[int, int, int] | None:
    """(value, digits written, next index): one numeral, a digit string in words ('zero three') or a cardinal in
    words ('one thousand nine hundred fifty eight'), ending where a gap holds one of stop_at_gap's characters."""
    if i >= len(toks):
        return None
    if _PLAIN_DIGITS.fullmatch(toks[i].text):
        return int(toks[i].text), len(toks[i].text), i + 1
    j = i
    while j < len(toks) and (_is_number_word(toks[j].text) or toks[j].text in ("oh", "and")):
        if j > i and (any(c in toks[j].gap for c in stop_at_gap) or interjection_oh(toks, j)):
            break
        j += 1
    while j > i and toks[j - 1].text == "and":
        j -= 1
    words = tuple(t.text for t in toks[i:j])
    if not words:
        return None
    digits = _digits(words)
    if digits is not None:
        return int(digits), len(digits), j
    value = _words_value(words)
    return None if value is None else (value, len(str(value)), j)


def _numeric_date(toks: Sequence[Token], i: int, pivot_yy: int) -> DateReading | None:
    """'3/3/1958', '03-03-1958', '0303 1958', and the same in words between slashes or hyphens; or month and day
    as two digits each in words followed by a full year ('oh three oh three nineteen fifty eight')."""
    # A date found here goes through the same ID-join and other-number-cue guard as a bare eight-digit run, since a
    # hyphen-spelled ID has the same groups ('KG, five-five-nine-eight, four-six-three-five' read as day 9, year 84).
    # A digit-word year still runs on across a comma: a caller who pauses inside the year ('ten-thirteen-forty, two')
    # means one year, and the guard, not the group, is what rejects an ID's next group.
    month = _number_group(toks, i, "/-")
    if month is not None and month[2] < len(toks) and any(c in toks[month[2]].gap for c in "/-"):
        day = _number_group(toks, month[2], "/-")
        if day is not None and day[2] < len(toks) and any(c in toks[day[2]].gap for c in "/-"):
            year = _number_group(toks, day[2], "/-")
            if year is not None:
                full = year[0] if year[1] == 4 else _pivot(year[0], pivot_yy) if year[1] == 2 else None
                if full is not None and _bare_date_context(toks, i, year[2], need_cue=False, join_after_comma=False):
                    return _make(full, month[0], day[0], i, year[2] - 1)
    words = [x.text for x in toks]
    run, end = _digit_string(toks, i)
    # 0421 1949, 06151941, or the same in digit words: MMDD then the year, unless the context says another number
    if len(run) == 8 and _bare_date_context(toks, i, end, need_cue=False):
        return _make(int(run[4:]), int(run[:2]), int(run[2:4]), i, end - 1)
    split = _split_numerals(toks, i)
    if split is not None and len(split[0]) == 8 and _bare_date_context(toks, i, split[1], need_cue=True):
        run, end = split  # 1002-1960, 0521, 2004, 10, 13, 1942: MMDD then the year
        return _make(int(run[4:]), int(run[:2]), int(run[2:4]), i, end - 1)
    mm = _two_digit_words(words, i)
    if mm is not None and 1 <= mm[0] <= 12:
        dd = _two_digit_words(words, mm[1])
        if dd is not None:
            spoken_year = _year(toks, dd[1], pivot_yy, full_only=True)
            if spoken_year is not None:
                return _make(spoken_year[0], mm[0], dd[0], i, spoken_year[1] - 1)
    return None


def _digit_word_run(toks: Sequence[Token], i: int) -> str:
    """The digits of the digit words ('one', 'oh') starting at i, one per word, ending before an interjection."""
    out: list[str] = []
    j = i
    while j < len(toks) and (toks[j].text in UNITS or toks[j].text == "oh"):
        if j > i and interjection_oh(toks, j):
            break
        out.append("0" if toks[j].text == "oh" else str(UNITS[toks[j].text]))
        j += 1
    return "".join(out)


def _digit_string(toks: Sequence[Token], i: int) -> tuple[str, int]:
    """(digits, next index) of the numerals and digit words starting at i, separated only by whitespace."""
    out, j = "", i
    while j < len(toks) and (j == i or not toks[j].gap.strip()):
        t = toks[j].text
        if _PLAIN_DIGITS.fullmatch(t):
            out += t
        elif t in UNITS or t == "oh":
            out += "0" if t == "oh" else str(UNITS[t])
        else:
            break
        j += 1
    return out, j


_NUMERAL_GROUP_GAP = re.compile(r"\s*[,\-][\s,\-]*")


def _split_numerals(toks: Sequence[Token], i: int) -> tuple[str, int] | None:
    """(digits, next index) of a whole run of two or more plain numerals that a recogniser split with commas or
    hyphens ('1002-1960', '0521, 2004'), the same digit-group join the ID runs make. The run must
    be whole: no numeral joined the same way before it. None otherwise."""
    def numeral(k: int) -> bool:
        return 0 <= k < len(toks) and bool(_PLAIN_DIGITS.fullmatch(toks[k].text))

    if not numeral(i) or (numeral(i - 1) and _NUMERAL_GROUP_GAP.fullmatch(toks[i].gap)):
        return None
    out, j = toks[i].text, i + 1
    while numeral(j) and _NUMERAL_GROUP_GAP.fullmatch(toks[j].gap):
        out += toks[j].text
        j += 1
    return (out, j) if j > i + 1 else None


# Words callers use for a birth date: 'date of birth', 'birthday', 'birthdate', 'I was born', 'DOB'. Any word that
# starts with 'birth' counts, so the 'birthday's' and 'birthdays' a recogniser writes for 'birthday is' do too.
_BIRTH_WORDS = frozenset({"born", "dob", "dob's"})
# Words that announce some other number in the same turn: the other slots' cue words (extract.CUES) and the words
# a caller puts before a phone, group, member, account, claim or ID number.
_OTHER_NUMBER_CUES = frozenset(_words(
    "zip zipcode postal vin vehicle medicare mbi beneficiary policy deductible deductibles deductable pay paying "
    "payment owe balance amount number phone call callback group member account claim id"
))
BIRTH_CUE_REACH = 8  # tokens, as the ID runs' cue reach (extract.CUE_REACH)
_ID_SEPARATOR = re.compile(r"[\s,.\-]*")  # what joins two pieces of an ID run (extract.id_runs)


def _birth_word(t: str) -> bool:
    return t.startswith("birth") or t in _BIRTH_WORDS


def _bare_date_context(
    toks: Sequence[Token], first: int, end: int, need_cue: bool, join_after_comma: bool = True
) -> bool:
    """Whether eight digits with no date separators (tokens first .. end-1: '06151941', '0421 1949', '1002-1960',
    '0521, 2004') may be read as MMDD then the year; also asked of a month-day-year in slash or hyphen groups
    ('03-03-1958', 'three-three-fifty eight'), with need_cue False and join_after_comma False. Eight digits are also the
    shape of an ID ('KL 0512-1987' is a Quillon policy number), so the run is no date when:
    - an ID piece is joined to it, before or after, by what joins an ID run ('KL', 'CR,', '1EG4-'; an article 'a'
      and an interjection 'Oh' do not count, nor anything across a sentence break after the run, nor, when
      join_after_comma is False, anything after a comma that follows the run: a slash or hyphen date ends at its
      year, so '03/03/1958, B as in boy' keeps the date and '03-03-1958-44' or '03-03-1958 KL' does not);
    - walking back from it at most BIRTH_CUE_REACH tokens, another number's cue ('policy', 'number', 'call') comes
      before any birth word (another number on the way ends the walk: a cue speaks for the number right after it);
    - need_cue (groups split by commas or hyphens, '1002-1960', the shape a recogniser writes for an ID) and the
      walk found no birth word. One numeral or groups split by spaces are still read with no cue at all, as
      before: the recogniser often garbles the cue itself ('fate of verses, 10131942', 'data first is 0410
      1950')."""
    def id_joined(k: int, gap: str, after: bool) -> bool:
        if not 0 <= k < len(toks) or not _ID_SEPARATOR.fullmatch(gap) or interjection_oh(toks, k):
            return False
        if after and (_SENTENCE_BREAK.search(gap) or (not join_after_comma and "," in gap)):
            return False
        piece = id_piece(toks, k)
        return piece is not None and not piece.article

    if id_joined(first - 1, toks[first].gap, after=False):
        return False
    if end < len(toks) and id_joined(end, toks[end].gap, after=True):
        return False
    for k in range(first - 1, max(-1, first - 1 - BIRTH_CUE_REACH), -1):
        t = toks[k].text
        if _birth_word(t):
            return True
        if t in _OTHER_NUMBER_CUES:
            return False
        if _is_numeral(t) or t in UNITS:
            break
    return not need_cue


def dates(toks: Sequence[Token], pivot_yy: int = PIVOT_YY) -> list[DateReading]:
    """Every date in the tokens, left to right, none overlapping."""
    found = []
    i = 0
    while i < len(toks):
        reading = _date_at(toks, i, pivot_yy)
        if reading is None:
            i += 1
        else:
            found.append(reading)
            i = reading.last + 1
    return found


def spoken_date(text: str, pivot_yy: int = PIVOT_YY) -> date | None:
    """A date in text: 'March third nineteen fifty eight', 'March 3rd, 1958', '3/3/1958',
    'oh three oh three nineteen fifty eight', 'the third of March, fifty eight'. None when there is none."""
    found = dates(tokens(text), pivot_yy)
    return found[0].value if found else None


# ---- carriers ----


def _plain(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


MAX_CARRIER_RATIO = 0.25


def match_carrier(text: str, carriers: Sequence[str]) -> str | None:
    """The catalogue carrier the text names, modelling what the agent would write.

    Text and names are lower-cased with punctuation removed. Each name is compared with every window of
    consecutive words in the text whose word count is the name's plus or minus one; an exact window wins.
    Otherwise the name with the smallest character-level Levenshtein distance divided by the name's length is
    accepted when that ratio is <= 0.25 and no other name ties it. None otherwise.
    """
    words = _plain(text)
    if not words:
        return None
    best: dict[str, float] = {}
    for name in carriers:
        target = " ".join(_plain(name))
        size = len(target.split())
        windows = {" ".join(words[i : i + n]) for n in (size - 1, size, size + 1) if n > 0
                   for i in range(len(words) - n + 1)}
        if target in windows:
            return name
        # The distance is at least the length difference, so a window that much longer or shorter cannot reach
        # the ratio; skipping it changes no answer.
        near = [w for w in windows if abs(len(w) - len(target)) <= MAX_CARRIER_RATIO * len(target)]
        best[name] = min((levenshtein(w, target) / len(target) for w in near), default=float("inf"))
    ratio = min(best.values())
    winners = [name for name, r in best.items() if r == ratio]
    return winners[0] if ratio <= MAX_CARRIER_RATIO and len(winners) == 1 else None
