"""Public catalogue: fictional carriers, their policy-number formats, the deductible set and ZIP prefixes.

This is configuration an agency already has (which carriers it writes, their number formats), not truth.
Generator, checker and STT prompt all read it. It never holds an utterance's values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Carrier:
    name: str            # fictional; never a real insurer (a test checks a denylist)
    policy_format: str   # full-match regex over the canonical policy number, e.g. r"HPM\d{7}"
    example: str         # one canonical policy number that matches policy_format
    in_base_prompt: bool  # listed in the base STT vocabulary prompt (10 of the 20 carriers)


@dataclass(frozen=True)
class Catalogue:
    carriers: tuple[Carrier, ...]           # exactly 20
    deductibles: tuple[int, ...]            # allowed deductible amounts in whole dollars
    zip_prefixes: dict[str, tuple[tuple[int, int], ...]]  # state code -> inclusive 3-digit prefix ranges
    zip_prefix_source: str                  # where the prefix ranges come from (URL or document name)
    zip_prefix_status: str                  # whether the ranges were checked against that source

    def carrier_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.carriers)


@cache
def load_catalogue() -> Catalogue:
    """Read data/carriers.json and data/zip_prefixes.json (once per process; the files are package data)."""
    carriers_doc = json.loads((DATA_DIR / "carriers.json").read_text(encoding="utf-8"))
    zips_doc = json.loads((DATA_DIR / "zip_prefixes.json").read_text(encoding="utf-8"))
    carriers = tuple(
        Carrier(c["name"], c["policy_format"], c["example"], bool(c["in_base_prompt"]))
        for c in carriers_doc["carriers"]
    )
    prefixes = {
        state: tuple((int(lo), int(hi)) for lo, hi in ranges) for state, ranges in zips_doc["states"].items()
    }
    return Catalogue(
        carriers=carriers,
        deductibles=tuple(int(d) for d in carriers_doc["deductibles"]),
        zip_prefixes=prefixes,
        zip_prefix_source=zips_doc["source"],
        zip_prefix_status=zips_doc["status"],
    )


def vocab_prompt(catalogue: Catalogue, extended: bool = False) -> str:
    """STT vocabulary prompt: the 10 base carriers, or all 20 when extended (look-alike vocab_prompt_extended)."""
    names = [c.name for c in catalogue.carriers if extended or c.in_base_prompt]
    return "Insurance carriers: " + ", ".join(names) + "."
