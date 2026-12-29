"""Generator side: random valid slot values and how a caller says them.

Never imported by the checker, the pipeline or the scorer's extraction path.
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta
from decimal import Decimal

from policyear.catalogue import Catalogue
from policyear.validators import REFERENCE_DATE, vin_check_digit

UNITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
ORDINAL_UNITS = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
ORDINAL_TEENS = (
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth",
)
MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December",
)
NATO = {
    "A": "alpha", "B": "bravo", "C": "charlie", "D": "delta", "E": "echo", "F": "foxtrot", "G": "golf", "H": "hotel",
    "J": "juliet", "K": "kilo", "L": "lima", "M": "mike", "N": "november", "P": "papa", "Q": "quebec", "R": "romeo",
    "S": "sierra", "T": "tango", "U": "uniform", "V": "victor", "W": "whiskey", "X": "x-ray", "Y": "yankee",
    "Z": "zulu",
}
# "B as in boy": everyday words, none of them a digit word or one of postproc.DISCOURSE_WORDS.
AS_IN = {
    "A": "apple", "B": "boy", "C": "cat", "D": "david", "E": "edward", "F": "frank", "G": "george", "H": "henry",
    "J": "john", "K": "king", "L": "larry", "M": "mary", "N": "nancy", "P": "peter", "Q": "queen", "R": "robert",
    "S": "sam", "T": "tom", "U": "uncle", "V": "victor", "W": "william", "X": "x-ray", "Y": "yellow", "Z": "zebra",
}
LETTER_STYLES = (("plain", 0.6), ("nato", 0.2), ("as_in", 0.2))
VIN_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
VIN_ALPHABET = VIN_LETTERS + "0123456789"
MBI_LETTERS = "ACDEFGHJKMNPQRTUVWXY"  # CMS: A-Z without S, L, O, I, B, Z
# Public manufacturer WMIs (Honda US, Ford truck, Chevrolet, Toyota Canada, VW Mexico, Toyota US, Tesla, Honda Japan,
# Toyota Japan, Hyundai, BMW, Nissan US, Chrysler).
WMIS = ("1HG", "1FT", "1G1", "2T1", "3VW", "4T1", "5YJ", "JHM", "JTD", "KMH", "WBA", "1N4", "1C4")
# ISO 3779 model-year codes (position 10): no I, O, Q, U, Z or 0.
MODEL_YEAR_CODES = "ABCDEFGHJKLMNPRSTVWXY123456789"
VIN_CHUNKS = ((5, 5, 7), (3, 6, 8), (4, 4, 4, 5), (6, 5, 6))
MBI_CHUNKS = ((4, 3, 4), (3, 4, 4), (6, 5))
# share of IDs given an adjacent repeated digit on purpose (the dataset design asks for at least 40% overall)
FORCE_REPEAT = 0.45
SAY_DOUBLE = 0.5  # chance a run of two (three) equal digits is said "double X" ("triple X")
ADULT_AGES, MEDICARE_AGES = (18, 95), (65, 95)


def cardinal(n: int) -> str:
    """0 <= n <= 9999 in words, no "and": 1250 -> "one thousand two hundred fifty"."""
    if not 0 <= n <= 9999:
        raise ValueError(n)
    if n < 10:
        return UNITS[n]
    if n < 20:
        return TEENS[n - 10]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + UNITS[n % 10])
    parts = []
    if n >= 1000:
        parts.append(UNITS[n // 1000] + " thousand")
        n %= 1000
    if n >= 100:
        parts.append(UNITS[n // 100] + " hundred")
        n %= 100
    if n:
        parts.append(cardinal(n))
    return " ".join(parts)


def ordinal(n: int) -> str:
    """1 <= n <= 31: "first" ... "thirty first"."""
    if n < 10:
        return ORDINAL_UNITS[n]
    if n < 20:
        return ORDINAL_TEENS[n - 10]
    if n % 10 == 0:
        return TENS[n // 10][:-1] + "ieth"
    return TENS[n // 10] + " " + ORDINAL_UNITS[n % 10]


def ordinal_suffix(n: int) -> str:
    """3 -> "3rd", 11 -> "11th", 22 -> "22nd"."""
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _with_repeat(chars: list[str], digit_positions: list[int], rng: random.Random) -> None:
    """Copy a digit onto its right neighbour at a random adjacent pair of digit positions (in place)."""
    pairs = [i for i in digit_positions if i + 1 in digit_positions]
    if pairs:
        i = rng.choice(pairs)
        chars[i + 1] = chars[i]


def _random_vin(rng: random.Random) -> str:
    chars = list(rng.choice(WMIS))
    chars += [rng.choice(VIN_ALPHABET) for _ in range(5)]
    chars += ["0", rng.choice(MODEL_YEAR_CODES), rng.choice(VIN_ALPHABET)]
    chars += [rng.choice("0123456789") for _ in range(6)]
    if rng.random() < FORCE_REPEAT:
        _with_repeat(chars, list(range(11, 17)), rng)
    chars[8] = vin_check_digit("".join(chars))
    return "".join(chars)


def _random_mbi(rng: random.Random) -> str:
    def letter() -> str:
        return rng.choice(MBI_LETTERS)

    def either() -> str:
        return rng.choice(MBI_LETTERS + "0123456789")

    def digit() -> str:
        return rng.choice("0123456789")

    chars = [rng.choice("123456789"), letter(), either(), digit(), letter(), either(), digit(), letter(), letter()]
    chars += [digit(), digit()]
    if rng.random() < FORCE_REPEAT:
        _with_repeat(chars, [i for i, ch in enumerate(chars) if ch.isdigit()], rng)
    return "".join(chars)


_FORMAT_PIECE = re.compile(r"(\\d|\[A-HJ-NPR-Z\]|[A-Z])(?:\{(\d+)\})?")


def _random_policy_number(policy_format: str, rng: random.Random) -> str:
    """A value of a catalogue policy format, which uses only literal capitals, [A-HJ-NPR-Z]{n} and \\d{n}."""
    chars: list[str] = []
    pos = 0
    while pos < len(policy_format):
        piece = _FORMAT_PIECE.match(policy_format, pos)
        if piece is None:
            raise ValueError(f"unsupported policy format {policy_format!r} at {pos}")
        count = int(piece.group(2) or 1)
        token = piece.group(1)
        for _ in range(count):
            if token == "\\d":
                chars.append(rng.choice("0123456789"))
            elif token.startswith("["):
                chars.append(rng.choice(VIN_LETTERS))
            else:
                chars.append(token)
        pos = piece.end()
    if rng.random() < FORCE_REPEAT:
        _with_repeat(chars, [i for i, ch in enumerate(chars) if ch.isdigit()], rng)
    return "".join(chars)


def _random_dob(rng: random.Random, ages: tuple[int, int]) -> str:
    youngest, oldest = ages
    latest = _years_before(REFERENCE_DATE, youngest)
    earliest = _years_before(REFERENCE_DATE, oldest + 1) + timedelta(days=1)
    return (earliest + timedelta(days=rng.randint(0, (latest - earliest).days))).isoformat()


def _years_before(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year - years)
    except ValueError:  # 29 February in a non-leap year
        return day.replace(year=day.year - years, day=28)


def random_value(
    slot_type: str, rng: random.Random, catalogue: Catalogue, context: dict[str, str], *, medicare: bool = False
) -> str:
    """A canonical value (slots.py) that passes its validator. medicare: DOB ages 65 to 95 instead of 18 to 95."""
    if slot_type == "vin":
        return _random_vin(rng)
    if slot_type == "mbi":
        return _random_mbi(rng)
    if slot_type == "policy_number":
        carrier = next(c for c in catalogue.carriers if c.name == context["carrier"])
        return _random_policy_number(carrier.policy_format, rng)
    if slot_type == "zip":
        prefixes = [p for lo, hi in catalogue.zip_prefixes[context["state"]] for p in range(lo, hi + 1)]
        return f"{rng.choice(prefixes):03d}{rng.randint(0, 99):02d}"
    if slot_type == "dob":
        return _random_dob(rng, MEDICARE_AGES if medicare else ADULT_AGES)
    if slot_type == "deductible":
        return str(rng.choice(catalogue.deductibles))
    if slot_type == "amount":
        return f"{Decimal(rng.randint(2500, 400000)) / 100:.2f}"  # canonical: always two decimals, "25.00"
    if slot_type == "carrier":
        return rng.choice(catalogue.carrier_names())
    raise ValueError(f"unknown slot type {slot_type!r}")


# ---- spoken forms ----


def _pick_style(rng: random.Random) -> str:
    roll, total = rng.random(), 0.0
    for style, share in LETTER_STYLES:
        total += share
        if roll < total:
            return style
    return LETTER_STYLES[-1][0]


def _say_letter(ch: str, style: str) -> str:
    if style == "nato":
        return NATO[ch]
    if style == "as_in":
        return f"{ch} as in {AS_IN[ch]}"
    return ch


def _say_chunk(chunk: str, zero: str, style: str, rng: random.Random) -> str:
    """Characters of one ID chunk in words; runs of equal digits may come out as "double X" / "triple X"."""
    words: list[str] = []
    i = 0
    while i < len(chunk):
        ch = chunk[i]
        if not ch.isdigit():
            words.append(_say_letter(ch, style))
            i += 1
            continue
        run = 1
        while i + run < len(chunk) and chunk[i + run] == ch:
            run += 1
        word = zero if ch == "0" else UNITS[int(ch)]
        if run in (2, 3) and rng.random() < SAY_DOUBLE:
            words.append(("double " if run == 2 else "triple ") + word)
        else:
            words.extend([word] * run)
        i += run
    return " ".join(words)


def _split(value: str, sizes: tuple[int, ...]) -> list[str]:
    out, start = [], 0
    for size in sizes:
        out.append(value[start : start + size])
        start += size
    return out


def _policy_chunks(value: str) -> list[str]:
    """Letter runs and digit runs, digit runs over four long cut into threes and fours, then 2 to 4 chunks."""
    runs = re.findall(r"[A-Z]+|\d+", value)
    pieces: list[str] = []
    for run in runs:
        if run.isdigit() and len(run) > 4:
            sizes = {5: (2, 3), 6: (3, 3), 7: (3, 4), 8: (4, 4), 9: (3, 3, 3), 10: (3, 3, 4)}[len(run)]
            pieces.extend(_split(run, sizes))
        else:
            pieces.append(run)
    while len(pieces) > 1 and min(len(p) for p in pieces) == 1:
        i = next(i for i, p in enumerate(pieces) if len(p) == 1)
        j = i + 1 if i + 1 < len(pieces) else i - 1
        a, b = sorted((i, j))
        pieces[a : b + 1] = [pieces[a] + pieces[b]]
    while len(pieces) > 4:
        i = min(range(len(pieces) - 1), key=lambda k: len(pieces[k]) + len(pieces[k + 1]))
        pieces[i : i + 2] = [pieces[i] + pieces[i + 1]]
    if len(pieces) == 1:
        half = len(value) // 2
        pieces = [value[:half], value[half:]]
    return pieces


def _year_words(year: int) -> str:
    if year >= 2000:
        return "two thousand" + ("" if year == 2000 else " " + UNITS[year - 2000])
    return f"{cardinal(year // 100)} {_two_digits(year % 100)}"


def _two_digits(n: int) -> str:
    return f"oh {UNITS[n]}" if n < 10 else cardinal(n)


def _say_dob(value: str, rng: random.Random) -> tuple[list[str], str]:
    born = date.fromisoformat(value)
    month = MONTHS[born.month - 1]
    form = rng.randrange(3)
    if form == 0:
        return [f"{month} {ordinal(born.day)} {_year_words(born.year)}"], f"{month} {born.day}, {born.year}"
    if form == 1:
        spoken = f"{_two_digits(born.month)} {_two_digits(born.day)} {_year_words(born.year)}"
        return [spoken], f"{born.month:02d}/{born.day:02d}/{born.year}"
    if born.year == 2000:
        short, short_written = "two thousand", "2000"
    else:
        short, short_written = _two_digits(born.year % 100), f"'{born.year % 100:02d}"
    spoken = f"the {ordinal(born.day)} of {month}, {short}"
    return [spoken], f"the {ordinal_suffix(born.day)} of {month}, {short_written}"


def _say_deductible(value: str, rng: random.Random) -> tuple[list[str], str]:
    n = int(value)
    forms = [cardinal(n)]
    if n == 1000:
        forms.append("a thousand")
    if 1100 <= n <= 9900 and n % 100 == 0 and n % 1000 != 0:
        forms.append(f"{cardinal(n // 100)} hundred")
    if n >= 1100 and n % 1000 != 0 and n % 100 >= 10 and (n // 100) % 10 != 0:
        forms.append(f"{cardinal(n // 100)} hundred {cardinal(n % 100)}")
    if n % 100 >= 10 and n >= 100:
        forms.append(f"{cardinal(n // 100)} {cardinal(n % 100)}")
    spoken = rng.choice(forms) + (" dollars" if rng.random() < 0.4 else "")
    return [spoken], f"${n:,}"


def _say_amount(value: str) -> tuple[list[str], str]:
    amount = Decimal(value)
    dollars, cents = int(amount), int((amount * 100) % 100)
    spoken = (
        f"{cardinal(dollars)} dollar{'s' if dollars != 1 else ''} and {cardinal(cents)} cent{'s' if cents != 1 else ''}"
    )
    return [spoken], f"${amount:,.2f}"


def say(slot_type: str, value: str, rng: random.Random) -> tuple[list[str], str]:
    """(spoken chunks, written form). Chunks are joined with short pauses when rendered; the written form is how
    a careful human transcriber would write the value (numerals, upper-case IDs, '$1,250', 'March 3, 1958')."""
    if slot_type in ("vin", "mbi", "policy_number", "zip"):
        zero, style = rng.choice(("zero", "oh")), _pick_style(rng)
        written = value
        if slot_type == "vin":
            chunks = _split(value, rng.choice(VIN_CHUNKS))
        elif slot_type == "mbi":
            sizes = rng.choice(MBI_CHUNKS)
            chunks = _split(value, sizes)
            if sizes == (4, 3, 4):
                written = "-".join(chunks)
        elif slot_type == "policy_number":
            chunks = _policy_chunks(value)
        else:
            chunks = [value]
        return [_say_chunk(c, zero, style, rng) for c in chunks], written
    if slot_type == "dob":
        return _say_dob(value, rng)
    if slot_type == "deductible":
        return _say_deductible(value, rng)
    if slot_type == "amount":
        return _say_amount(value)
    if slot_type == "carrier":
        return [value], value
    raise ValueError(f"unknown slot type {slot_type!r}")
