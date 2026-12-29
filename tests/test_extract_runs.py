"""Extractor details: how runs are matched to slot types, articles and capitals, joins on split groups.

The recogniser-style lines are made-up values in the forms the first DEV transcripts showed, never copied
from a held-out transcript."""

from __future__ import annotations

from datetime import date

import pytest

from policyear.extract import extract_slots, extract_slots_detailed
from policyear.normalize import match_carrier, spoken_date

PELL = {"state": "OH", "carrier": "Pell River Casualty"}  # \d{10}
BRINEMOOR = {"state": "OH", "carrier": "Brinemoor Casualty"}  # [A-HJ-NPR-Z]\d{9}
CALLOWAY = {"state": "OH", "carrier": "Calloway Ridge Insurance"}  # CR\d{8}


def test_each_digit_slot_takes_the_run_shaped_like_it_whatever_the_order():
    text = "zip oh two one three nine, VIN 1HGCM82633A004352 and policy 3308125947"
    got = extract_slots(text, ("policy_number", "vin", "zip"), PELL)
    assert got == {"policy_number": "3308125947", "vin": "1HGCM82633A004352", "zip": "02139"}


def test_a_value_with_a_dropped_digit_is_reported_as_said():
    got = extract_slots("policy 330812594 and zip 0213", ("policy_number", "zip"), PELL)
    assert got == {"policy_number": "330812594", "zip": "0213"}


def test_a_run_too_unlike_the_slot_is_missing_not_forced_in():
    assert extract_slots("the VIN is one two three", ("vin",), {}) == {"vin": None}


def test_a_cue_breaks_a_near_tie():
    text = "my zip is two one three nine four and the other one is nine four three three"
    assert extract_slots(text, ("zip",), {})["zip"] == "21394"
    cued = "nine four three three and the zip is two one three nine"
    assert extract_slots(cued, ("zip",), {})["zip"] == "2139", "the cued run wins a one-character difference"


def test_a_leading_a_is_read_as_the_letter_only_where_the_format_wants_a_letter():
    spoken = "it's a three zero zero five five one eight two nine"
    assert extract_slots(spoken, ("policy_number",), BRINEMOOR)["policy_number"] == "A300551829"
    assert extract_slots("so a 962, 288, 5653.", ("policy_number",), PELL)["policy_number"] == "9622885653"


def test_capital_letters_and_nato_words_beside_digits_are_letters():
    got = extract_slots_detailed("It says 1TE7 UR, 2JY11. Thanks.", ("mbi",), {})
    assert got.values == {"mbi": "1TE7UR2JY11"} and got.joins == {}
    got = extract_slots_detailed("It should be Charlie Romeo. Double 280. Double 679.", ("policy_number",), CALLOWAY)
    assert got.values == {"policy_number": "CR22806679"} and got.joins == {"policy_number": ("repeat", "space")}
    got = extract_slots_detailed("the card is 7P27, a 5.8, MQ66.", ("mbi",), {})
    assert got.values == {"mbi": "7P27A58MQ66"} and got.joins == {"mbi": ("decimal",)}


def test_a_capitalised_vin_chunk_of_any_length_is_letters_beside_another_piece():
    """Whisper writes VIN chunks as one capitalised word ('JHMJOX'); a six-letter chunk is as much a part of the VIN
    as a five-letter one. Made-up VIN, valid check digit, in the dev form."""
    assert extract_slots("VIN JHGCMX, OS8DK, 861112.", ("vin",), {}) == {"vin": "JHGCMX0S8DK861112"}
    assert extract_slots("the VIN is JHGCMX OS8DK 861112.", ("vin",), {}) == {"vin": "JHGCMX0S8DK861112"}
    assert extract_slots("THANKS so much", ("vin",), {}) == {"vin": None}, "a capitalised word alone is no ID"


def test_a_capitalised_word_never_extends_a_whole_valid_vin_or_mbi():
    """A capitalised word after a finished ID is the next word, not more letters. Made-up
    values (valid VIN check digit, valid MBI shape)."""
    assert extract_slots("my VIN is 1HGCM82633A004352 THANKS", ("vin",), {}) == {"vin": "1HGCM82633A004352"}
    assert extract_slots("MBI 1EG4-TE5-MK73, MEDICARE", ("mbi",), {}) == {"mbi": "1EG4TE5MK73"}
    assert extract_slots("VIN JHGCMX, OS8DK, 861112 THANKS", ("vin",), {}) == {"vin": "JHGCMX0S8DK861112"}


def test_a_written_o_reads_as_zero_inside_an_id():
    got = extract_slots("the VIN is JHMJ-O-X, OS8-DK, 8-6-1-1-2.", ("vin",), {})
    assert got == {"vin": "JHMJ0X0S8DK86112"}


def test_dob_is_the_date_after_its_cue_and_takes_its_tokens():
    text = "my date of birth is 04-21-1949 and the zip, 02139"
    assert extract_slots(text, ("dob", "zip"), {}) == {"dob": "1949-04-21", "zip": "02139"}
    spoken = "born oh three oh three nineteen fifty eight then I moved to oh two one three nine"
    assert extract_slots(spoken, ("zip", "dob"), {}) == {"zip": "02139", "dob": "1958-03-03"}


def test_amount_prefers_money_and_deductible_its_cue():
    assert extract_slots("policy 3308125947, I'll pay $2,800 and one cent", ("policy_number", "amount"), PELL) == {
        "policy_number": "3308125947", "amount": "2800.01"
    }
    assert extract_slots("I owe one hundred eighty four dollars and twenty cents", ("amount",), {}) == {
        "amount": "184.20"
    }
    assert extract_slots("for, like, two years and the deductible is five hundred", ("deductible",), {}) == {
        "deductible": "500"
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("May 4th 2005", date(2005, 5, 4)),
        ("04-21-1949", date(1949, 4, 21)),
        ("0421 1949", date(1949, 4, 21)),
        ("April twenty first, one nine four nine", date(1949, 4, 21)),
        ("December twenty, one thousand nine hundred fifty six", date(1956, 12, 20)),
        ("zero three/twenty/one thousand nine hundred fifty eight", date(1958, 3, 20)),
        ("the eighth of September, 'zero seven", date(2007, 9, 8)),
        ("February thirtieth, nineteen fifty", None),  # not a calendar date
    ],
)
def test_more_date_forms(text: str, expected: date | None):
    assert spoken_date(text) == expected


def test_a_carrier_tie_is_no_match():
    names = ("Abel Mutual", "Abel Mutuel")
    assert match_carrier("abel mutual", names) == "Abel Mutual"
    assert match_carrier("abel mutuxl", names) is None, "equally near two names: the agent could not tell"


@pytest.mark.parametrize(
    ("text", "asked", "context", "expected"),
    [
        ("so 330, 812, 5947. Oh, and thanks.", ("policy_number",), PELL, {"policy_number": "3308125947"}),
        ("my zip is 07302. Oh, and one more thing", ("zip",), {}, {"zip": "07302"}),
        ("It's 07302. Oh I almost forgot", ("zip",), {}, {"zip": "07302"}),
        ("date of birth 06-14-1952. Oh, my carrier", ("dob",), {}, {"dob": "1952-06-14"}),
        ("date of birth zero six-one four-one nine five two. Oh, my carrier", ("dob",), {}, {"dob": "1952-06-14"}),
        ("born June fourteenth one nine five two. Oh, and", ("dob",), {}, {"dob": "1952-06-14"}),
        ("the deductible the same so. 750. Oh, thanks", ("deductible",), {}, {"deductible": "750"}),
        ("zip is seven three oh two. oh five", ("zip",), {}, {"zip": "730205"}),
    ],
    ids=["policy", "zip", "zip-capitalised", "dob-numerals", "dob-digit-words", "dob-spelled-year", "deductible",
         "lower-case-oh-is-a-digit"],
)
def test_an_oh_opening_the_next_sentence_is_not_a_trailing_zero(text, asked, context, expected):
    """'Oh,' after a sentence break is an interjection Whisper writes; it ends a digit run, a
    number phrase and a digit-word date. A lower-case 'oh' with no comma after it still reads as a zero."""
    assert extract_slots(text, asked, context) == expected


def test_a_sentence_break_between_numerals_joins_and_counts_as_space():
    """The join 'Double 280. Double 679.' needs is labelled 'space' (JOIN_KINDS is a fixed
    set); the same rule glues a next sentence's numeral on, which the bench line and docstring say."""
    got = extract_slots_detailed("Policy 330 812. 5947, thanks.", ("policy_number",), PELL)
    assert got.values == {"policy_number": "3308125947"} and got.joins == {"policy_number": ("space",)}
    assert extract_slots("my zip is 07302. 2 cars", ("zip",), {}) == {"zip": "073022"}
