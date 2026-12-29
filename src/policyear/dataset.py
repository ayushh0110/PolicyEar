"""Dataset files and their readers.

<dataset>/manifest.json         seed, n, counts per split, template bank sha256
<dataset>/utterances.jsonl      PUBLIC: utt_id, split, flow, asked, context. No text, no values.
<dataset>/truth/<utt_id>.json   PRIVATE: template_id, text (spoken, the TTS input), written (reference transcript),
                                segments [{kind, text, pause_after_ms}], slots [{type, value, span_spoken,
                                span_written}]; spans are [start, end) character offsets into text / written.
Only the renderer and the scorer read truth/.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST = "manifest.json"
UTTERANCES = "utterances.jsonl"
TRUTH_DIR = "truth"


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    split: str
    flow: str
    asked: tuple[str, ...]
    context: dict[str, str]


@dataclass(frozen=True)
class Segment:
    kind: str
    text: str
    pause_after_ms: int


@dataclass(frozen=True)
class SlotTruth:
    type: str
    value: str
    span_spoken: tuple[int, int]
    span_written: tuple[int, int]


@dataclass(frozen=True)
class Truth:
    utt_id: str
    template_id: str
    text: str
    written: str
    segments: tuple[Segment, ...]
    slots: tuple[SlotTruth, ...]


@dataclass(frozen=True)
class Manifest:
    root: Path
    utterances_path: Path
    truth_dir: Path


def manifest_paths(dataset_dir: Path) -> Manifest:
    root = Path(dataset_dir)
    return Manifest(root=root, utterances_path=root / UTTERANCES, truth_dir=root / TRUTH_DIR)


def dataset_sha256(dataset_dir: Path) -> str:
    """Identity of a dataset: sha256 of its manifest, which records the seed, size, bank hash and public file hash."""
    return hashlib.sha256((Path(dataset_dir) / MANIFEST).read_bytes()).hexdigest()


def read_utterances(dataset_dir: Path) -> dict[str, Utterance]:
    out: dict[str, Utterance] = {}
    for line in (Path(dataset_dir) / UTTERANCES).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["utt_id"]] = Utterance(
            utt_id=row["utt_id"],
            split=row["split"],
            flow=row["flow"],
            asked=tuple(row["asked"]),
            context=dict(row["context"]),
        )
    return out


def read_truth(dataset_dir: Path) -> dict[str, Truth]:
    out: dict[str, Truth] = {}
    for path in sorted((Path(dataset_dir) / TRUTH_DIR).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        out[doc["utt_id"]] = Truth(
            utt_id=doc["utt_id"],
            template_id=doc["template_id"],
            text=doc["text"],
            written=doc["written"],
            segments=tuple(Segment(s["kind"], s["text"], int(s["pause_after_ms"])) for s in doc["segments"]),
            slots=tuple(
                SlotTruth(s["type"], s["value"], _span(s["span_spoken"]), _span(s["span_written"]))
                for s in doc["slots"]
            ),
        )
    return out


def _span(pair: list[int]) -> tuple[int, int]:
    start, end = pair
    return int(start), int(end)
