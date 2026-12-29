"""Transcript post-processors (system-under-test side): two planted bugs and two harmless rewrites.

Written independently of the checker's normaliser; never imports normalize, extract, validators or anything that
reads truth. `asked` is the turn's public dialogue state.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

DISCOURSE_WORDS: tuple[str, ...] = ("okay so", "you know", "i mean", "like", "yeah", "well")


def collapse_repeated_digits(text: str, asked: Sequence[str] = ()) -> str:
    """Bug (ITN): inside a run of digits (numerals or digit words incl. 'oh'), an immediately repeated digit is
    written once, and 'double X' / 'triple X' become 'X'.

    Digits are runs when they are read one at a time: digit words, digits inside a token that mixes letters and
    digits ('1HGCM82633A004352'), and numerals of five or more digits, with a leading zero, or next to another
    numeral across a space, comma or dash ('962, 288, 5653'). Money ('$1,000', '25 dollars') and lone short numbers
    ('500', a day, a year) are not runs, so the bug touches IDs and ZIPs, not amounts or dates."""
    text = _REPEAT_WORD.sub(lambda m: m.group(2), text)
    text = _REPEATED_DIGIT_WORDS.sub(lambda m: m.group(1), text)
    out, last = [], 0
    for numeral in _numerals(text):
        m = numeral.match
        out.append(text[last : m.start()])
        out.append(_REPEATED_DIGIT.sub(r"\1", m.group()) if numeral.digit_run else m.group())
        last = m.end()
    out.append(text[last:])
    return _ALNUM_REPEATS.sub(lambda m: _REPEATED_DIGIT.sub(r"\1", m.group()), "".join(out))


_DIGIT_WORD = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)"
_REPEAT_WORD = re.compile(rf"\b(double|triple)\s+({_DIGIT_WORD}\b|\d)", re.IGNORECASE)
_REPEATED_DIGIT_WORDS = re.compile(rf"\b({_DIGIT_WORD})(?:[\s,\-]+\1)+\b", re.IGNORECASE)
_REPEATED_DIGIT = re.compile(r"(\d)\1+")
# Tokens mixing letters and digits (a VIN or policy number written as one word). An ordinal ('22nd') is not one.
_ALNUM_REPEATS = re.compile(r"\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)(?![0-9]+(?:st|nd|rd|th)\b)[A-Za-z0-9]+\b")
# A numeral standing alone (not glued to letters): digits with optional ',' / '.' groups, and a '$' before it.
_NUMERAL = re.compile(r"(?<![A-Za-z0-9$])\$?\d+(?:[,.]\d+)*(?![A-Za-z0-9])")
_MONEY_AFTER = re.compile(r"\s*(dollars?|bucks|cents?)\b", re.IGNORECASE)
_GROUP_SEPARATOR = re.compile(r"[\s,\-]+")


def _is_money(text: str, m: re.Match[str]) -> bool:
    return m.group().startswith("$") or bool(_MONEY_AFTER.match(text, m.end())) or bool(
        re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", m.group())
    )


@dataclass(frozen=True)
class _Numeral:
    match: re.Match[str]
    money: bool
    grouped: bool  # one of two or more numerals joined by spaces, commas or dashes ('962, 288, 5653')
    after_month: bool  # its group follows a month name: a date ('March 3, 1958')
    after_repeat: bool  # right after 'double' / 'triple'

    @property
    def digit_run(self) -> bool:
        """Read one digit at a time: an ID or ZIP, not an amount, a date or a lone short number."""
        if self.money:
            return False
        digits = re.sub(r"\D", "", self.match.group())
        if len(digits) >= 5 or (len(digits) > 1 and digits.startswith("0")):
            return True
        return (self.grouped and not self.after_month) or self.after_repeat


def _numerals(text: str) -> list[_Numeral]:
    found = list(_NUMERAL.finditer(text))
    money = [_is_money(text, m) for m in found]
    joined = [
        k > 0 and not money[k] and not money[k - 1]
        and _GROUP_SEPARATOR.fullmatch(text[found[k - 1].end() : found[k].start()]) is not None
        for k in range(len(found))
    ]
    out: list[_Numeral] = []
    for k, m in enumerate(found):
        start = k
        while joined[start]:
            start -= 1
        grouped = joined[k] or (k + 1 < len(found) and joined[k + 1])
        before = re.findall(r"[A-Za-z]+", text[: found[start].start()])  # the words before the group
        after_month = bool(before) and before[-1].lower() in _MONTHS
        after_repeat = k == start and re.search(r"\b(?:double|triple)\s+$", text[: m.start()], re.I) is not None
        out.append(_Numeral(m, money[k], grouped, after_month, after_repeat))
    return out


_MONTHS = frozenset(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december")
)


def zip_to_int(text: str, asked: Sequence[str] = ()) -> str:
    """Bug (slot-aware ITN): when 'zip' is asked, the first standalone five-digit run after the word 'zip' (or, with
    none, the last standalone five-digit run) is rewritten as int(run) in numerals, dropping leading zeros. A run
    that touches letters is part of an ID and never cast, so the bug moves the ZIP and nothing else."""
    if "zip" not in asked:
        return text
    words = list(_WORD.finditer(text))
    runs = [r for r in _digit_runs(text, words) if len(r.digits) == 5]
    zip_at = next((i for i, w in enumerate(words) if w.group().lower() == "zip"), None)
    standalone = [r for r in runs if not _touches_letters(text, words, r)]  # never a chunk of a VIN or policy ID
    after_zip = [r for r in standalone if zip_at is not None and r.first > zip_at]
    if after_zip:
        target = after_zip[0]
    elif standalone:
        target = standalone[-1]
    else:
        return text
    return text[: target.start] + str(int(target.digits)) + text[target.end :]


_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+")
_SEPARATOR = re.compile(r"[\s,\-]*")
_DIGIT_WORDS = {
    w: str(i) for i, w in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"))
}
_DIGIT_WORDS["oh"] = "0"
_REPEATS = {"double": 2, "triple": 3}


@dataclass(frozen=True)
class _Run:
    first: int  # index of its first word
    last: int  # index of its last word
    start: int  # character span in the text
    end: int
    digits: str


def _digit_runs(text: str, words: list[re.Match[str]]) -> list[_Run]:
    """Maximal runs of digit words, 'double/triple <digit word>' and numerals, separated only by spaces, commas or
    dashes."""
    runs: list[_Run] = []
    i = 0
    while i < len(words):
        digits, first, j = "", i, i
        while j < len(words):
            token = words[j].group().lower()
            if token.isdigit():
                piece, width = token, 1
            elif token in _DIGIT_WORDS:
                piece, width = _DIGIT_WORDS[token], 1
            elif token in _REPEATS and j + 1 < len(words) and words[j + 1].group().lower() in _DIGIT_WORDS:
                piece, width = _DIGIT_WORDS[words[j + 1].group().lower()] * _REPEATS[token], 2
            else:
                break
            if j > first and not _SEPARATOR.fullmatch(text[words[j - 1].end() : words[j].start()]):
                break
            digits += piece
            j += width
        if digits:
            runs.append(_Run(first, j - 1, words[first].start(), words[j - 1].end(), digits))
            i = j
        else:
            i += 1
    return runs


def _touches_letters(text: str, words: list[re.Match[str]], run: _Run) -> bool:
    """A run next to a spelled letter ("... C M eight two six ..."), or glued to letters with no space between
    ("1HGCM82633A004352"), is part of an ID, not a ZIP on its own."""
    for k in (run.first - 1, run.last + 1):
        if 0 <= k < len(words):
            token = words[k].group()
            gap = text[words[k].end() : run.start] if k < run.first else text[run.end : words[k].start()]
            if (len(token) == 1 and token.isalpha() and token.lower() not in ("a", "i")) or (
                any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
            ) or (gap == "" and token.isalpha()):
                return True
    return False


def discourse_filter(text: str, asked: Sequence[str] = ()) -> str:
    """Harmless: remove DISCOURSE_WORDS as whole words/phrases, case-insensitive."""
    kept = _DISCOURSE.sub(" ", text)
    return _SPACES.sub(" ", kept).strip()


# Longest phrase first, so "okay so" goes before any shorter word inside it; a comma right after the phrase goes
# with it. Word boundaries keep "likely" and "wellness" whole.
_DISCOURSE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(DISCOURSE_WORDS, key=len, reverse=True)) + r")\b,?",
    re.IGNORECASE,
)
_SPACES = re.compile(r"\s{2,}")


def numbers_as_words(text: str, asked: Sequence[str] = ()) -> str:
    """Harmless by construction: a numeral is rewritten as words only where the text marks what it is and the words
    keep that mark, so it reads the same as an ID's digits, an amount or a date as before.

    - Money ('$' before it, or 'dollar(s)' / 'bucks' / 'cent(s)' after it): cardinal words with the money word,
      '$1,250.40' -> 'one thousand two hundred fifty dollars and forty cents'. A '$' amount whose cents are not two
      digits or that already has a money word after it, a decimal before 'dollars', and a million or more stay.
    - A one-word ordinal: '3rd' -> 'third', '20th' -> 'twentieth'. '21st' stays ('twenty first' also says twenty).
    - A single digit: its word, which is the same digit in an ID and the same number in an amount or a date.
    - A leading zero ('02139', '08'): digit words; a leading zero makes it a digit string, never a quantity.
    A digit or leading-zero numeral stays when it follows 'double' / 'triple' or sits beside a number word
    ('twenty 5'), where the words would merge with their neighbour, and a lone '1' stays after a word that makes
    'one' a pronoun ('the 1'). Every other numeral ('444', '1500', '962, 288, 5653', '2636326') stays as written: it
    reads as digits or as a quantity, and no single word form keeps both."""
    text = _ORDINAL.sub(lambda m: _ordinal_words(int(m.group(1))) if _one_word_ordinal(int(m.group(1))) else m.group(),
                        text)
    out, last = [], 0
    for m in _NUMERAL.finditer(text):
        out.append(text[last : m.start()])
        out.append(_said(text, m))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


_ORDINAL = re.compile(r"(?<![A-Za-z0-9])(\d{1,2})(?:st|nd|rd|th)\b")
_UNIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TEEN_WORDS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
               "nineteen")
_TENS_WORDS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL_UNITS = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
_ORDINAL_TEENS = ("tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
                  "seventeenth", "eighteenth", "nineteenth")
_NUMBER_WORDS = frozenset(_UNIT_WORDS + _TEEN_WORDS + _TENS_WORDS[2:] + ("hundred", "thousand", "oh"))
# 'one' after these words is a pronoun ('the one', 'a good one'), so a '1' there is left as a numeral.
_ONE_AS_PRONOUN_AFTER = frozenset(
    ("a", "the", "this", "that", "which", "another", "each", "every", "no", "new", "old", "same", "other", "good")
)
_MONEY_BEFORE_WORD = re.compile(r"\s*(?:dollars?|bucks)\b", re.IGNORECASE)
_CENTS_AFTER = re.compile(r"\s*cents?\b", re.IGNORECASE)
_WORD_BEFORE = re.compile(r"([A-Za-z]+)[^A-Za-z0-9]*$")
_WORD_AFTER = re.compile(r"^[^A-Za-z0-9]*([A-Za-z]+)")
_MILLION = 1_000_000


def _one_word_ordinal(n: int) -> bool:
    return 1 <= n <= 20 or n == 30


def _said(text: str, m: re.Match[str]) -> str:
    """The words for one numeral, or the numeral itself where no word form keeps every reading."""
    raw = m.group()
    money_word_after = bool(_MONEY_BEFORE_WORD.match(text, m.end()))
    cents_after = bool(_CENTS_AFTER.match(text, m.end()))
    if raw.startswith("$"):
        whole, _, cents = raw[1:].replace(",", "").partition(".")
        if int(whole) >= _MILLION or money_word_after or cents_after or (cents and len(cents) != 2):
            return raw
        said = _cardinal_words(int(whole)) + (" dollar" if int(whole) == 1 and not cents else " dollars")
        return said + (f" and {_cardinal_words(int(cents))} cents" if cents else "")
    if money_word_after or cents_after:
        plain = raw.replace(",", "")
        return raw if not plain.isdigit() or int(plain) >= _MILLION else _cardinal_words(int(plain))
    if not raw.isdigit() or not (len(raw) == 1 or raw.startswith("0")):
        return raw
    before = _WORD_BEFORE.search(text[: m.start()])
    after = _WORD_AFTER.match(text[m.end() :])
    neighbours = {w.group(1).lower() for w in (before, after) if w is not None}
    if neighbours & (_NUMBER_WORDS | {"double", "triple"}):
        return raw
    if raw == "1" and before is not None and before.group(1).lower() in _ONE_AS_PRONOUN_AFTER:
        return raw
    return _digit_words(raw)


def _cardinal_words(n: int) -> str:
    """0 <= n < 1,000,000 in words, no 'and': 1250 -> 'one thousand two hundred fifty'."""
    if n < 10:
        return _UNIT_WORDS[n]
    if n < 20:
        return _TEEN_WORDS[n - 10]
    if n < 100:
        return _TENS_WORDS[n // 10] + ("" if n % 10 == 0 else " " + _UNIT_WORDS[n % 10])
    if n < 1000:
        return _UNIT_WORDS[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _cardinal_words(n % 100))
    if n < _MILLION:
        return _cardinal_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _cardinal_words(n % 1000))
    raise ValueError(f"no words for {n}")


def _ordinal_words(n: int) -> str:
    if n < 10:
        return _ORDINAL_UNITS[n]
    if n < 20:
        return _ORDINAL_TEENS[n - 10]
    return _TENS_WORDS[n // 10][:-1] + "ieth"


def _digit_words(digits: str) -> str:
    return " ".join(_UNIT_WORDS[int(d)] for d in digits)


POSTPROCESSORS = {
    "collapse_repeated_digits": collapse_repeated_digits,
    "zip_to_int": zip_to_int,
    "discourse_filter": discourse_filter,
    "numbers_as_words": numbers_as_words,
}
