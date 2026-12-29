"""Slot readers: cue use, one span per slot, IDs are not ZIPs, values reported as said."""

from __future__ import annotations

from policyear.extract import SUPPORTED_TYPES, extract_slots
from policyear.slots import SLOT_TYPES


def test_a_fragment_unlike_the_slot_is_missing_and_keys_match_asked():
    got = extract_slots("the VIN is one H G C M", ("vin", "zip"), {})
    assert set(got) == {"vin", "zip"} and got["vin"] is None and got["zip"] is None
    assert set(SUPPORTED_TYPES) == set(SLOT_TYPES)


def test_zip_takes_the_digit_string_after_its_cue():
    text = "policy three three oh one two eight four four nine one and the zip is oh two one three nine"
    assert extract_slots(text, ("zip",), {})["zip"] == "02139"


def test_zip_without_a_cue_takes_the_length_closest_to_five():
    text = "it is three three oh one two eight four four nine one and I moved to oh two one three nine"
    assert extract_slots(text, ("zip",), {})["zip"] == "02139"


def test_digits_inside_a_spelled_id_are_not_a_zip():
    text = "one H G C M eight two six three three A zero zero four three five two"
    assert extract_slots(text, ("zip",), {})["zip"] is None


def test_zip_is_reported_as_said_not_repaired():
    assert extract_slots("zip two one three nine", ("zip",), {})["zip"] == "2139"
    assert extract_slots("zip is 2139", ("zip",), {})["zip"] == "2139"


def test_deductible_is_the_amount_nearest_its_cue_and_never_a_date():
    text = "born March third nineteen fifty eight and the deductible at twelve fifty"
    assert extract_slots(text, ("dob", "deductible"), {})["deductible"] == "1250"
    assert extract_slots("I think fifteen hundred for the deductible", ("deductible",), {})["deductible"] == "1500"


def test_one_span_fills_one_slot():
    text = "garaged at ZIP 91119 deductible, let's do $1,000"
    assert extract_slots(text, ("zip", "deductible"), {}) == {"zip": "91119", "deductible": "1000"}


def test_a_deductible_with_cents_keeps_them():
    assert extract_slots("deductible five hundred dollars and fifty cents", ("deductible",), {}) == {
        "deductible": "500.50"
    }


def test_nothing_numeric_is_missing():
    assert extract_slots("the least likely dollars", ("deductible", "zip"), {}) == {"deductible": None, "zip": None}
