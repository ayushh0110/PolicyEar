"""Slot types and outcome labels. Shared vocabulary only: no values, no templates."""

from __future__ import annotations

from typing import Literal

# Order is the order of rows in every report.
SLOT_TYPES: tuple[str, ...] = ("vin", "mbi", "policy_number", "zip", "dob", "deductible", "amount", "carrier")

# Canonical value forms, used by truth files, the extractor and the scorer alike:
#   vin            17 upper-case characters, e.g. "1HGCM82633A004352"
#   mbi            11 upper-case characters, no dashes, e.g. "1EG4TE5MK73"
#   policy_number  upper-case letters and digits, no separators, in the carrier's format
#   zip            5 digits as a string, leading zeros kept, e.g. "02139"
#   dob            ISO date, e.g. "1958-03-03"
#   deductible     whole dollars as a string, e.g. "1250"
#   amount         dollars with exactly two decimals, e.g. "184.20"
#   carrier        the carrier's catalogue name, e.g. as listed in data/carriers.json

Outcome = Literal["correct", "silent", "detectable", "missing"]
OUTCOMES: tuple[str, ...] = ("correct", "silent", "detectable", "missing")
# silent      extracted value differs from truth and passes the slot's validator (would land in the AMS unnoticed)
# detectable  extracted value differs from truth and fails the validator (the agent could re-ask)
# missing     no value extracted (the agent would re-ask)
