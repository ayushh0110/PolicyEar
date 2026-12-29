"""Generator-side number words, ID chunking and flow shares."""

from __future__ import annotations

import random
import re
from pathlib import Path

from policyear.catalogue import load_catalogue
from policyear.dataset import read_truth
from policyear.generate import _flow_counts, generate_dataset
from policyear.spoken import _policy_chunks, cardinal, ordinal, ordinal_suffix, random_value, say
from policyear.validators import validate


def test_number_words():
    assert cardinal(0) == "zero" and cardinal(15) == "fifteen" and cardinal(40) == "forty"
    assert cardinal(1250) == "one thousand two hundred fifty" and cardinal(4000) == "four thousand"
    assert [ordinal(n) for n in (1, 3, 12, 20, 22, 30, 31)] == [
        "first", "third", "twelfth", "twentieth", "twenty second", "thirtieth", "thirty first",
    ]
    assert [ordinal_suffix(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd",
    ]


def test_policy_numbers_come_in_two_to_four_chunks_with_no_single_characters():
    catalogue = load_catalogue()
    rng = random.Random(3)
    for carrier in catalogue.carriers:
        for _ in range(20):
            value = random_value("policy_number", rng, catalogue, {"carrier": carrier.name})
            chunks = _policy_chunks(value)
            assert "".join(chunks) == value and 2 <= len(chunks) <= 4, (value, chunks)
            assert min(len(c) for c in chunks) >= 2, (value, chunks)


def test_random_values_pass_their_validators_for_every_type():
    catalogue = load_catalogue()
    rng = random.Random(11)
    for slot in ("vin", "mbi", "zip", "dob", "deductible", "amount", "carrier"):
        for state in sorted(catalogue.zip_prefixes):
            value = random_value(slot, rng, catalogue, {"state": state})
            assert validate(slot, value, {"state": state}), (slot, value, state)


def test_amounts_are_spoken_with_dollars_and_cents():
    chunks, written = say("amount", "1184.05", random.Random(0))
    assert chunks == ["one thousand one hundred eighty four dollars and five cents"] and written == "$1,184.05"


def test_flow_counts_add_up_for_every_size():
    for total in (1, 5, 10, 20, 37, 100):
        counts = _flow_counts(total)
        assert sum(counts.values()) == total, (total, counts)


# The canonical forms of slots.py, written out here independently of validators.py, so a value that passes a
# lenient validator but is not canonical (as "184.2" once did) fails this test.
CANONICAL = {
    "vin": re.compile(r"[A-HJ-NPR-Z0-9]{17}"),
    "mbi": re.compile(r"[1-9][A-Z0-9]{10}"),
    "policy_number": re.compile(r"[A-Z0-9]+"),
    "zip": re.compile(r"\d{5}"),
    "dob": re.compile(r"\d{4}-\d{2}-\d{2}"),
    "deductible": re.compile(r"[1-9]\d*"),
    "amount": re.compile(r"(0|[1-9]\d*)\.\d{2}"),
}


def test_every_generated_value_is_in_its_canonical_form(tmp_path: Path):
    catalogue = load_catalogue()
    root = generate_dataset(tmp_path / "ds", n=200, seed=0).root
    seen: set[str] = set()
    for truth in read_truth(root).values():
        for slot in truth.slots:
            seen.add(slot.type)
            if slot.type == "carrier":
                assert slot.value in catalogue.carrier_names(), slot
            else:
                assert CANONICAL[slot.type].fullmatch(slot.value), slot
    assert seen == set(CANONICAL) | {"carrier"}
    rng = random.Random(0)
    amounts = [random_value("amount", rng, catalogue, {}) for _ in range(2000)]
    assert all(CANONICAL["amount"].fullmatch(a) for a in amounts)
    assert any(a.endswith("0") for a in amounts), "values like 184.20 and 25.00 must keep their trailing zero"


def test_the_amount_validator_takes_only_the_canonical_form():
    assert validate("amount", "184.20") and validate("amount", "25.00")
    assert not validate("amount", "184.2") and not validate("amount", "25") and not validate("amount", "025.00")


def test_dataset_files_are_written_with_lf_on_every_os(tmp_path: Path):
    """The dataset's identity is the sha256 of manifest.json, and the manifest records the template bank's sha256,
    so a CRLF write on Windows (Path.write_text's default there) would change the hash for the same seed. Every
    text file is written with newline='\\n'; .gitattributes keeps the checked-out bank in LF."""
    root = generate_dataset(tmp_path / "d", n=6, seed=0).root
    written = [p for p in root.rglob("*") if p.is_file()]
    assert written and not [p.name for p in written if b"\r" in p.read_bytes()]
