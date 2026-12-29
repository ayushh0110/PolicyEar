"""Sealed wording: a third wording of the template bank, written by a separate session that never sees the code.

Its sha256 is written down (SEALED.md) before the code it will score is frozen; the file itself lives outside this
repo. It is scored once, after the code is frozen, with `policyear bench --templates FILE --expect-sha256 HEX`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


class SealedMismatch(ValueError):
    """The template file does not hash to the committed value."""


def verify_sealed(path: Path, expected_sha256: str) -> str:
    """Return the file's sha256 when it equals expected_sha256 (case-insensitive); raise SealedMismatch otherwise."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected_sha256.strip().lower():
        raise SealedMismatch(f"sha256 mismatch for {path}: file is {digest}, expected {expected_sha256.lower()}")
    return digest
