"""The planted ZIP integer-cast bug moves exactly the ZIP and only when ZIP was asked."""

from __future__ import annotations

from policyear.postproc import zip_to_int


def test_casts_the_run_after_the_word_zip():
    assert zip_to_int("the zip is zero two one three nine thanks", ("zip",)) == "the zip is 2139 thanks"
    assert zip_to_int("My ZIP is 02139.", ("zip",)) == "My ZIP is 2139."


def test_without_the_word_it_takes_the_last_standalone_five_digit_run():
    text = "VIN one H G C M eight two six three three A and I moved to oh two one double three"
    assert zip_to_int(text, ("vin", "zip")) == "VIN one H G C M eight two six three three A and I moved to 2133"


def test_leaves_text_alone_when_zip_was_not_asked_or_there_is_no_run():
    assert zip_to_int("the zip is zero two one three nine", ("vin",)) == "the zip is zero two one three nine"
    assert zip_to_int("one H G C M zero two six three three A", ("zip",)) == "one H G C M zero two six three three A"


def test_a_zip_without_leading_zero_keeps_its_value():
    assert zip_to_int("nine oh two one oh", ("zip",)) == "90210"


def test_a_misheard_zip_never_moves_a_vin_chunk_after_the_cue():
    # The ZIP came back as four digits, so no five-digit run is the ZIP; the VIN's chunks must stay as they are.
    spoken = "zip is oh two one three and the VIN is one H G C M eight two six three three A"
    assert zip_to_int(spoken, ("zip", "vin")) == spoken
    written = "zip is 0213, VIN 1HGCM82633A004352"
    assert zip_to_int(written, ("zip", "vin")) == written
    assert zip_to_int("VIN 1HGCM82633A004352 and zip 02139", ("zip", "vin")) == "VIN 1HGCM82633A004352 and zip 2139"
