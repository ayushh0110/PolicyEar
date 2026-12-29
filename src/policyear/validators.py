"""Format validators per slot type (checker side).

A wrong value that passes its validator is a silent error. Rules:
- vin: 17 characters from 0-9 and A-Z without I, O, Q; position 9 is the ISO 3779 / 49 CFR 565.15 check digit
  (transliteration A-H=1-8, J-N=1-5, P=7, R=9, S-Z=2-9; weights 8,7,6,5,4,3,2,10,0,9,8,7,6,5,4,3,2; sum mod 11,
  10 written as X).
- mbi: CMS Medicare Beneficiary Identifier, 11 characters: position 1 is 1-9; 2, 5, 8, 9 are letters;
  3 and 6 are a letter or a digit; 4, 7, 10, 11 are digits 0-9; letters exclude S, L, O, I, B, Z.
- policy_number: full match of a catalogue carrier's policy_format; of context["carrier"]'s format when given.
- zip: 5 digits whose 3-digit prefix lies in an assigned range; in context["state"]'s ranges when given.
- dob: a real calendar date, age 16 to 110 inclusive on REFERENCE_DATE.
- deductible: in the catalogue's deductible set.
- amount: 1.00 to 100000.00, written with exactly two decimals (weak by nature; most amount errors are silent).
- carrier: one of the catalogue names.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal

from policyear.catalogue import load_catalogue

# Fixed so results never depend on the wall clock.
REFERENCE_DATE = date(2026, 12, 1)
MIN_AGE, MAX_AGE = 16, 110
MIN_AMOUNT, MAX_AMOUNT = Decimal("1.00"), Decimal("100000.00")

_VIN = re.compile(r"[A-HJ-NPR-Z0-9]{17}")
_VIN_VALUES = {
    **{str(d): d for d in range(10)},
    **dict(zip("ABCDEFGH", range(1, 9), strict=True)),
    **dict(zip("JKLMN", range(1, 6), strict=True)),
    "P": 7,
    "R": 9,
    **dict(zip("STUVWXYZ", range(2, 10), strict=True)),
}
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
_MBI_LETTER = "[AC-HJKMNP-RT-Y]"  # A-Z without S, L, O, I, B, Z
_MBI = re.compile(
    rf"[1-9]{_MBI_LETTER}({_MBI_LETTER}|\d)\d{_MBI_LETTER}({_MBI_LETTER}|\d)\d{_MBI_LETTER}{_MBI_LETTER}\d\d"
)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_AMOUNT = re.compile(r"(0|[1-9]\d*)\.\d{2}")  # the canonical form only (slots.py): "184.20", never "184.2"


def vin_check_digit(vin: str) -> str:
    """The check digit ('0'-'9' or 'X') a 17-character VIN should carry at position 9."""
    if len(vin) != 17 or any(ch not in _VIN_VALUES for ch in vin):
        raise ValueError(f"not a 17-character VIN alphabet string: {vin!r}")
    remainder = sum(_VIN_VALUES[ch] * w for ch, w in zip(vin, _VIN_WEIGHTS, strict=True)) % 11
    return "X" if remainder == 10 else str(remainder)


def _vin(value: str, context: Mapping[str, str]) -> bool:
    return bool(_VIN.fullmatch(value)) and vin_check_digit(value) == value[8]


def _mbi(value: str, context: Mapping[str, str]) -> bool:
    return bool(_MBI.fullmatch(value))


def _policy_number(value: str, context: Mapping[str, str]) -> bool:
    carriers = load_catalogue().carriers
    if "carrier" in context:
        carriers = tuple(c for c in carriers if c.name == context["carrier"])
    return any(re.fullmatch(c.policy_format, value) for c in carriers)


def _zip(value: str, context: Mapping[str, str]) -> bool:
    if not re.fullmatch(r"\d{5}", value):
        return False
    prefixes = load_catalogue().zip_prefixes
    states = [context["state"]] if "state" in context else list(prefixes)
    prefix = int(value[:3])
    return any(lo <= prefix <= hi for state in states for lo, hi in prefixes.get(state, ()))


def _dob(value: str, context: Mapping[str, str]) -> bool:
    if not _ISO_DATE.fullmatch(value):
        return False
    try:
        born = date.fromisoformat(value)
    except ValueError:
        return False
    had_birthday = (REFERENCE_DATE.month, REFERENCE_DATE.day) >= (born.month, born.day)
    age = REFERENCE_DATE.year - born.year - (0 if had_birthday else 1)
    return MIN_AGE <= age <= MAX_AGE


def _deductible(value: str, context: Mapping[str, str]) -> bool:
    return bool(re.fullmatch(r"[1-9]\d*", value)) and int(value) in load_catalogue().deductibles


def _amount(value: str, context: Mapping[str, str]) -> bool:
    return bool(_AMOUNT.fullmatch(value)) and MIN_AMOUNT <= Decimal(value) <= MAX_AMOUNT


def _carrier(value: str, context: Mapping[str, str]) -> bool:
    return value in load_catalogue().carrier_names()


_RULES: dict[str, Callable[[str, Mapping[str, str]], bool]] = {
    "vin": _vin,
    "mbi": _mbi,
    "policy_number": _policy_number,
    "zip": _zip,
    "dob": _dob,
    "deductible": _deductible,
    "amount": _amount,
    "carrier": _carrier,
}


def validate(slot_type: str, value: str, context: Mapping[str, str] | None = None) -> bool:
    """True when value is a well-formed value of slot_type (canonical form, see slots.py)."""
    return _RULES[slot_type](value, context or {})
