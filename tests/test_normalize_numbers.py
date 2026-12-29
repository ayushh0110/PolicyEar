"""Number phrases and amounts: the layer the zip and deductible readers stand on."""

from __future__ import annotations

from decimal import Decimal

import pytest

from policyear.extract import id_runs
from policyear.normalize import in_date_context, number_phrases, spoken_amount, tokens


def _phrases(text: str) -> list[tuple[tuple[str, ...], str | None, Decimal | None]]:
    return [(p.words, p.digits, p.amount) for p in number_phrases(tokens(text))]


def test_digit_strings_keep_leading_zeros_and_expand_repeats():
    assert _phrases("oh two one double three") == [(("oh", "two", "one", "double", "three"), "02133", None)]
    assert _phrases("zip 02139.") == [(("02139",), "02139", None)]


def test_a_numeral_with_a_leading_zero_is_never_money():
    assert spoken_amount("02139") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("seven fifty", Decimal(750)),
        ("twenty five hundred", Decimal(2500)),
        ("twelve hundred fifty", Decimal(1250)),
        ("fifty cents", Decimal("0.50")),
        ("two dollars and one hundred cents", None),  # cents over 99
        ("five hundred dollars and", Decimal(500)),  # a trailing 'and' is not part of the amount
        ("two one three", None),  # a digit string, not an amount
        ("five hundred and five hundred", None),  # two amounts: ambiguous
    ],
)
def test_amount_forms(text: str, expected: Decimal | None):
    assert spoken_amount(text) == expected


def test_one_as_a_pronoun_is_not_a_number():
    assert _phrases("have a good one") == []
    assert _phrases("that one") == []
    assert _phrases("one") == [(("one",), "1", Decimal(1))]


def test_a_lone_oh_is_an_interjection():
    assert _phrases("oh, um, okay") == []


def test_commas_split_numerals_but_not_words():
    assert [p[0] for p in _phrases("March 3, 1958")] == [("3",), ("1958",)]
    assert [p[0] for p in _phrases("five hundred, dollars")] == [("five", "hundred", "dollars")]


def test_date_context_follows_months_ordinals_and_the_numeral_before():
    for text, flags in (
        ("March 3, 1958 and 500", [True, True, False]),
        ("March third nineteen fifty eight", [True]),
        ("the third of March, fifty eight", [True]),
        ("five hundred", [False]),
    ):
        toks = tokens(text)
        phrases = number_phrases(toks)
        assert [in_date_context(toks, p, phrases) for p in phrases] == flags, text


def _runs(text: str) -> list[str]:
    return [r.chars for r in id_runs(tokens(text), set())]


def test_id_runs_read_spelled_letters_and_keep_articles_out():
    assert _runs("one H G C M eight, B as in boy two") == ["1HGCM8B2"]
    assert _runs("three three A zero zero") == ["33A00"], "a spelled A between ID characters is a letter"
    assert _runs("pay a thousand dollars") == [], "an article before a number word is not a letter"
    assert _runs("it's a nine two") == ["92"], "an article before digits is left out (a policy reader may add it)"
    assert _runs("A V one one") == ["AV11"], "a leading A before a spelled letter is the letter"
    assert _runs("have a good one") == [], "'one' after 'good' is a pronoun"
    assert _runs("I think 3rd, xray") == ["X"], "ordinal numerals and 'i' are not ID characters"


def test_capitalised_words_are_letters_only_beside_another_piece():
    assert _runs("it says 1TE7 UR, 2JY11") == ["1TE7UR2JY11"]
    assert _runs("UM, it should be fine") == []
    assert _runs("the VIN is 1HGCM82633A004352") == ["1HGCM82633A004352"], "cue words in capitals are not letters"
