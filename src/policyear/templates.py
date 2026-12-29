"""Utterance template bank (generator side only) and its dev / held-out split.

data/templates.json:
  {"source": {"written_by": ..., "date": ..., "notes": ...},
   "templates": [{"id", "flow", "asked": [slot types], "context_keys": [...], "segments": [...]}]}
Segments are {"kind": "opener"|"slot"|"filler"|"closer", "text": "... {vin} ..."}; a slot segment names one
slot placeholder. Pauses are drawn by the generator, not written in the bank.
A template is held out when the first hex digit of sha256(template id) is in HELDOUT_FIRST_HEX (half).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

FLOWS: tuple[str, ...] = ("quote_intake", "policy_change", "medicare_intake", "billing_payment")
HELDOUT_FIRST_HEX = "01234567"
Split = Literal["dev", "heldout"]
SEGMENT_KINDS: tuple[str, ...] = ("opener", "slot", "filler", "closer")
DEFAULT_BANK = Path(__file__).resolve().parent / "data" / "templates.json"
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


@dataclass(frozen=True)
class Template:
    id: str
    flow: str
    asked: tuple[str, ...]
    context_keys: tuple[str, ...]
    segments: tuple[dict, ...]


@dataclass(frozen=True)
class Bank:
    source: dict
    templates: tuple[Template, ...]
    sha256: str  # of the file's bytes


def split_of(template_id: str) -> Split:
    first = hashlib.sha256(template_id.encode("utf-8")).hexdigest()[0]
    return "heldout" if first in HELDOUT_FIRST_HEX else "dev"


def load_bank(path: Path | None = None) -> Bank:
    """Read the bank (default data/templates.json). Raises ValueError when a template breaks the schema."""
    raw = (path or DEFAULT_BANK).read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    templates = tuple(_template(entry) for entry in doc["templates"])
    ids = [t.id for t in templates]
    if len(set(ids)) != len(ids):
        raise ValueError("template ids must be unique")
    return Bank(source=dict(doc["source"]), templates=templates, sha256=hashlib.sha256(raw).hexdigest())


def placeholders(text: str) -> list[str]:
    """Slot placeholders named in a segment's text, in order ("{vin}" -> "vin")."""
    return _PLACEHOLDER.findall(text)



def _template(entry: dict) -> Template:
    template = Template(
        id=entry["id"],
        flow=entry["flow"],
        asked=tuple(entry["asked"]),
        context_keys=tuple(entry["context_keys"]),
        segments=tuple(dict(seg) for seg in entry["segments"]),
    )
    if template.flow not in FLOWS:
        raise ValueError(f"{template.id}: unknown flow {template.flow!r}")
    kinds = [seg["kind"] for seg in template.segments]
    if any(kind not in SEGMENT_KINDS for kind in kinds) or kinds[0] != "opener" or kinds[-1] != "closer":
        raise ValueError(f"{template.id}: segments must run opener ... closer, got {kinds}")
    named = []
    for seg in template.segments:
        found = placeholders(seg["text"])
        if (seg["kind"] == "slot") != (len(found) == 1) or len(found) > 1:
            raise ValueError(f"{template.id}: a slot segment names exactly one placeholder, others none: {seg}")
        named.extend(found)
    if tuple(named) != template.asked or len(set(named)) != len(named):
        raise ValueError(f"{template.id}: asked {template.asked} does not match its slot segments {named}")
    return template
