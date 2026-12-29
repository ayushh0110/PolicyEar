"""Eight-digit dates of birth with no date separators (improve round 2, after the audit of round 1).

Groups split by commas or hyphens ('1002-1960', '0521, 2004', '10, 13, 1942'), the forms base.en wrote on the DEV
split, read as MMDD then the year only after a birth word with no other number's cue in between. No eight-digit
run, split by spaces or not split at all, is a date when it is joined to the pieces of an ID run ('KL', 'CR', '1EG4')
or follows another number's cue ('policy', 'number', 'callback'). The adversarial turns come from an
audit of that rule: the policy number must be kept and no DOB read.

Round 4 (after the audits of rounds 2 and 3): a month-day-year in slash or hyphen groups goes through the same
guard, so a hyphen-spelled ID ('KG, five-five-nine-eight, four-six-three-five') is no longer read as a DOB that
passes the validator. A digit-word group still runs on across a comma (round 3's comma stop was rolled back), so a
caller who pauses inside the year ('ten-thirteen-forty, two') still gets the true date."""

from __future__ import annotations

from datetime import date

import pytest

from policyear.extract import extract_slots
from policyear.normalize import spoken_date

QUILLON = {"carrier": "Quillon Indemnity"}  # KL + 8 digits
CALLOWAY = {"carrier": "Calloway Ridge Insurance"}  # CR + 8 digits
LARKSPUR = {"carrier": "Larkspur Valley Insurance"}  # LV + 8 digits


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # split by commas or hyphens, after a birth word (DEV forms)
        ("my date of birth is 1002-1960, and I'm at", date(1960, 10, 2)),
        ("my date of birth is 0207-1945, and while", date(1945, 2, 7)),
        ("Sure, my date of birth is 0521, 2004. Oh, my current insurance", date(2004, 5, 21)),
        ("Well, my birthday, 1109, 1953.", date(1953, 11, 9)),
        ("Well, my birthdays, 1109, 1953.", date(1953, 11, 9)),
        ("date of birthdays, 10, 13, 1942, and well", date(1942, 10, 13)),
        ("my date of birth is 042119, 49. Oh, my current", date(1949, 4, 21)),
        # split by spaces or not split, as before the round (DEV forms)
        ("Well, um, my birthday's 1109 1953. I am new to Medicare", date(1953, 11, 9)),
        ("And oh, my date of birth. Is 06151941. And a deductible", date(1941, 6, 15)),
        ("and my data birth is 02071945, and well the Medicare number", date(1945, 2, 7)),
        ("and all my data first is 0410 1950, and a deductible", date(1950, 4, 10)),  # cue garbled, still read
        ("zip codes, 75478, and my, uh, fate of verses, 10131942, and", date(1942, 10, 13)),  # the same
        ("0421 1949", date(1949, 4, 21)),
    ],
)
def test_dev_forms_read(text: str, expected: date):
    assert spoken_date(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "date of birth is 101942, and",  # six digits: month, day and year cannot be told apart
        "date of birth is 1019-42, and",  # six digits split the same way
        "zip 60808, 1000",  # nine digits
        "born 12345, 0421, 1949",  # eight digits are only the tail of a longer run
        "born 1332-1960",  # no month 13
        "born 0521. 2004",  # a sentence break does not join a date
        "1002-1960",  # split by a hyphen with no birth word
        "my number is 0521, 2004",  # another number's cue
        "date of birth is 12, 0521-2004",  # another number between the birth word and the run
    ],
)
def test_no_date(text: str):
    assert spoken_date(text) is None


@pytest.mark.parametrize(
    ("text", "asked", "context", "expected"),
    [
        ("My policy number is KL 0512-1987.", ("policy_number", "dob"), QUILLON,
         {"policy_number": "KL05121987", "dob": None}),
        ("My policy number is KL, 0512, 1987,", ("policy_number", "dob"), QUILLON,
         {"policy_number": "KL05121987", "dob": None}),
        ("My policy number is KL 0512 1987.", ("policy_number", "dob"), QUILLON,  # the old space rule's flaw
         {"policy_number": "KL05121987", "dob": None}),
        ("Policy is CR, 0512, 1987, and 03/03/1958.", ("policy_number", "dob"), CALLOWAY,
         {"policy_number": "CR05121987", "dob": "1958-03-03"}),
        ("Date of birth, the 10th of December, 44th. Policy LV 1103-2001.", ("dob", "policy_number"), LARKSPUR,
         {"dob": None, "policy_number": "LV11032001"}),
        ("Group number 1102-1975, born in nineteen fifty eight.", ("dob",), {}, {"dob": None}),
        ("My callback is 0412-1960.", ("dob",), {}, {"dob": None}),
        ("Call me at 0412-1960, born 1002-1960.", ("dob",), {}, {"dob": "1960-10-02"}),
        ("Call me at 312-555-0199, born 1002-1960.", ("dob",), {}, {"dob": "1960-10-02"}),
        ("Call me at 555-0199, born 1002-1960.", ("dob",), {}, {"dob": "1960-10-02"}),
        ("Medicare number 1EG4-0512-1987, and the 10th of December, 44th.", ("mbi", "dob"), {},
         {"mbi": "1EG405121987", "dob": None}),
        ("VIN 1HGCM, 8263-3001, A, born 101942.", ("vin", "dob"), {}, {"vin": "1HGCM82633001", "dob": None}),
    ],
)
def test_audit_turns_keep_the_id(text: str, asked: tuple[str, ...], context: dict[str, str],
                                 expected: dict[str, str | None]):
    assert extract_slots(text, asked, context) == expected


@pytest.mark.parametrize(
    ("text", "asked", "expected"),
    [
        ("My date of birth is 1002-1960, and my policy number is KL 0512-1987.", ("policy_number", "dob"),
         {"policy_number": "KL05121987", "dob": "1960-10-02"}),
        ("Policy number KL, 0512, 1987, and my date of birth is 0521, 2004.", ("policy_number", "dob"),
         {"policy_number": "KL05121987", "dob": "2004-05-21"}),
        ("Policy number KL 0512 1987, date of birth 0207 1945.", ("dob", "policy_number"),
         {"dob": "1945-02-07", "policy_number": "KL05121987"}),
    ],
)
def test_policy_number_and_dob_asked_together(text: str, asked: tuple[str, ...], expected: dict[str, str | None]):
    assert extract_slots(text, asked, QUILLON) == expected


def test_a_split_date_is_not_read_as_the_medicare_number():
    text = ("Alright, my date of birth is 1002-1960, and I'm at, um, 79347, and you wanted the Medicare number two, "
            "right, okay")
    got = extract_slots(text, ("dob", "zip", "mbi"), {"state": "IL"})
    assert got["dob"] == "1960-10-02"
    assert got["zip"] == "79347"
    assert got["mbi"] != "10021960"


def test_a_split_numeral_run_without_a_date_still_feeds_the_id_runs():
    text = "zip codes 608-04, and the policy"
    assert extract_slots(text, ("zip", "dob"), {}) == {"zip": "60804", "dob": None}


VELORIA = {"carrier": "Veloria Assurance"}  # the DEV clip's carrier (two letters + 8 digits)


@pytest.mark.parametrize(
    ("text", "asked", "context", "expected"),
    [
        # the round-2 audit's examples of the three-group rule's bug: each read a DOB that passes the validator
        ("That's KG, five-five-nine-eight, four-six-three-five.", ("policy_number", "dob"), VELORIA,
         {"policy_number": "KG55984635", "dob": None}),
        ("That's KG, five-five-nine-eight, four-six-three-five.", ("dob",), VELORIA, {"dob": None}),
        ("My phone is five-five-five, one-two-one-two.", ("dob",), {}, {"dob": None}),
        ("Account one-two-nine-eight, seven-four.", ("dob",), {}, {"dob": None}),
        # the DEV VIN clip: '...-six-zero, two-...' read as 2002-07-06
        ("Okay, the VIN, it's three-victor whiskey Juliet Foxtrot, four-tangled Juliet, six-seven, "
         "five-seven-six-zero, two-eight-four, and UM, it's going to be kept at my work now", ("vin", "dob"), {},
         {"vin": None, "dob": None}),
        # the DEV policy-number clip in full, with dob added to the asked set
        ("Okay, so, Vin is two-tangle one, five-tangle Bravo X-ray Lima six, Sierra X-ray five-one-seven-one-four-"
         "nine, and of the policy I wanted on. That's KG, five-five-nine-eight, four-six-three-five. I think that's "
         "my auto policy.", ("vin", "policy_number", "dob"), VELORIA,
         {"vin": "BXL6SX517149", "policy_number": "KG55984635", "dob": None}),
        # the round-2 audit's other three-group cases
        ("Policy KG 5-5-9-8-4-6-3-5.", ("policy_number", "dob"), VELORIA,
         {"policy_number": "KG55984635", "dob": None}),
        ("Policy 12-05-1987-44.", ("dob",), {}, {"dob": None}),
        ("Date of birth 3-3-58 and policy KG 5598 4635.", ("policy_number", "dob"), VELORIA,
         {"policy_number": "KG55984635", "dob": "1958-03-03"}),
        # the guard on a numeral slash or hyphen date: joined to ID pieces, or after another number's cue
        ("KG 05-12-1987", ("policy_number", "dob"), VELORIA, {"policy_number": "KG05121987", "dob": None}),
        ("It is 05-12-1987-44", ("dob",), {}, {"dob": None}),
        ("my group number, 11-02-1975", ("dob",), {}, {"dob": None}),
    ],
)
def test_three_group_rule_keeps_hyphen_spelled_ids(text: str, asked: tuple[str, ...], context: dict[str, str],
                                                   expected: dict[str, str | None]):
    assert extract_slots(text, asked, context) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # DEV forms
        ("Sure, my date of birth is 04-21-1949. Oh, my current insurance is, Brinemore Casualty.", date(1949, 4, 21)),
        ("Sure, my date of birth is 04-21-1949. All my current insurances.", date(1949, 4, 21)),
        ("Yes, I live in zip codes, 75478, and my date of birth is 10-13-1942, and well the Medicare number.",
         date(1942, 10, 13)),
        ("Yes, I live in zip codes 75478 and my date of birth is 10-13-1942 and well the Medicare number.",
         date(1942, 10, 13)),
        # other slash and hyphen forms that must still read
        ("born 03/03/1958, B as in boy", date(1958, 3, 3)),  # a comma after the year ends the date
        ("born 3/3/1958, two cars", date(1958, 3, 3)),
        ("my phone number is 555-0199 and it's 03/03/1958", date(1958, 3, 3)),  # the number ends the cue's reach
        ("Policy is KL 4071 8823 and I was born 03/03/1958.", date(1958, 3, 3)),
        ("my birthday is oh three-oh three-nineteen fifty eight", date(1958, 3, 3)),
        ("my birthday is three-three-fifty eight", date(1958, 3, 3)),
        ("date of birth, zero four - two one - one nine four nine", date(1949, 4, 21)),
        ("3/3/1958", date(1958, 3, 3)),
    ],
)
def test_slash_and_hyphen_dates_still_read(text: str, expected: date):
    assert spoken_date(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # the round-3 audit's honest dates with a pause inside the year: the comma stop read each as another date
        ("date of birth ten-thirteen-forty, two", date(1942, 10, 13)),
        ("date of birth, five-nine-eighty, four", date(1984, 5, 9)),
        ("my birthday is three-three-nineteen, fifty eight", date(1958, 3, 3)),
        ("born on twelve-five-nineteen, eighty seven", date(1987, 12, 5)),
        ("my birthday is three-twenty, one-fifty eight", date(1958, 3, 21)),
    ],
)
def test_a_pause_inside_a_digit_word_year_keeps_the_true_date(text: str, expected: date):
    assert spoken_date(text) == expected
    assert extract_slots(text, ("dob",), {}) == {"dob": expected.isoformat()}
