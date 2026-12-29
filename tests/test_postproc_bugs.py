"""The repeated-digit bug and the numbers-as-words rewrite: what they touch and what they leave alone."""

from __future__ import annotations

import pytest

from policyear.extract import extract_slots
from policyear.postproc import collapse_repeated_digits, numbers_as_words


def test_collapse_hits_ids_zips_and_spoken_runs():
    assert collapse_repeated_digits("VIN 1HGCM82633A004352") == "VIN 1HGCM8263A04352"
    assert collapse_repeated_digits("policy 3308125947 zip 00949") == "policy 308125947 zip 0949"
    assert collapse_repeated_digits("two two oh oh four, double seven one") == "two oh four, seven one"
    assert collapse_repeated_digits("Charlie Romeo, 2280, 6679") == "Charlie Romeo, 280, 679"


def test_collapse_leaves_money_dates_and_lone_numbers():
    for text in ("$1,000 deductible", "pay 1100 dollars", "born November 11, 1955", "I paid 500.", "the 22nd"):
        assert collapse_repeated_digits(text) == text, text


def test_numbers_as_words_rewrites_only_numerals_whose_role_is_written_on_them():
    assert numbers_as_words("$1,250") == "one thousand two hundred fifty dollars"
    assert numbers_as_words("$184.20 and $1") == "one hundred eighty four dollars and twenty cents and one dollar"
    assert numbers_as_words("$1,250.40") == "one thousand two hundred fifty dollars and forty cents"
    assert numbers_as_words("250 dollars and 5 cents") == "two hundred fifty dollars and five cents"
    assert numbers_as_words("March 3, 1958") == "March three, 1958"
    assert numbers_as_words("the 3rd of March, '58") == "the third of March, '58"
    assert numbers_as_words("zip 02139, so. 500.") == "zip zero two one three nine, so. 500."
    assert numbers_as_words("Tango Tango 2 9, thanks") == "Tango Tango two nine, thanks"


@pytest.mark.parametrize(
    "text",
    ["pay 1,250.40 dollars", "$12.5", "$40 dollars", "962, 288, 5653", "Double 7030", "Double 4", "zip 444",
     "the 21st", "twenty 5", "the 1 on file", "MBI 1EG4-TE5-MK73", "$2,000,000"],
)
def test_numbers_as_words_leaves_numerals_no_word_form_reads_the_same(text: str):
    """A bare multi-digit numeral reads as digits or as a quantity; a non-$ decimal, a compound ordinal and a digit
    beside 'double' or a number word would merge or change; numerals glued to letters are part of an ID."""
    assert numbers_as_words(text) == text


@pytest.mark.parametrize(
    ("text", "asked", "context"),
    [
        ("It should be Charlie Romeo, 2280, 6679.", ("policy_number",), {"carrier": "Calloway Ridge Insurance"}),
        ("the card is 7P27, a 5.8, MQ66.", ("mbi",), {}),
        ("my date of birth is 04-21-1949, so. 500.", ("dob", "deductible"), {}),
        ("my date of birth is 06-14-1952. Oh, my carrier is Pell River.", ("dob", "carrier"), {}),
        ("Zip is Double 7030, um, triple 1, 08", ("zip",), {}),
        ("I can pay $2,800 and one cent today", ("amount",), {}),
        ("so I'll pay 1,250.40 dollars on it", ("amount",), {}),
        ("Zip 737. Deductible, let's do $1,500. And that's it.", ("zip", "deductible"), {}),
        ("it'll be at 3737, and the policy number, so 330, 812, 5947.", ("zip", "policy_number"),
         {"carrier": "Pell River Casualty"}),
        ("Golf Sierra 9 Tango 08, Tango 2636326, the zip 0-125-2", ("vin", "zip"), {}),
        ("the 16th of October 44, and the zip code, it's 94334.", ("dob", "zip"), {}),
    ],
)
def test_numbers_as_words_keeps_the_values_of_split_recogniser_output(text, asked, context):
    """The by-construction look-alike stays harmless on the forms Whisper writes (the first DEV transcripts' forms,
    made-up values), not only on oracle text."""
    assert extract_slots(numbers_as_words(text), asked, context) == extract_slots(text, asked, context)
