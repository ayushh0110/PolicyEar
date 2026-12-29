"""Run directories: one pipeline config at one channel seed over one or more channels (the gate pools them).

<run>/run.json           dataset, dataset_sha256, backend, label, representative, config, channels, seed,
                         stt_model, clips, splits, elapsed_s
<run>/transcripts.jsonl  {clip_id, utt_id, channel, text} per clip and channel, sorted by (clip_id, channel)
<run>/clips/<clip_id>.<channel>.json   {key, raw}: one decode's raw STT output and its input key (resume)

transcripts.jsonl and then run.json are written last, each atomically: a directory without run.json is not a run,
so an interrupted transcription never reads as finished. A run.json without `splits` holds both splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from policyear.audio import write_atomic

RUN_FILE = "run.json"
TRANSCRIPTS = "transcripts.jsonl"
RUN_KEYS = (
    "dataset", "dataset_sha256", "backend", "label", "representative", "config", "channels", "seed", "stt_model",
    "clips", "splits",
)
SPLITS = ("dev", "heldout")
CLIP_OUTPUTS = "clips"


@dataclass(frozen=True)
class RunInfo:
    path: Path
    dataset: Path
    dataset_sha256: str
    backend: str
    label: str
    representative: bool  # True only for the reference backend
    config: str
    channels: tuple[str, ...]
    seed: int
    stt_model: str
    clips: int
    splits: tuple[str, ...] = SPLITS  # the splits it was transcribed on, sorted


Transcripts = dict[tuple[str, str], tuple[str, str]]


def write_run(run_dir: Path, info: dict, rows: list[dict]) -> Path:
    """Write transcripts.jsonl, then run.json (info: RUN_KEYS plus anything extra, such as elapsed_s)."""
    missing = [k for k in RUN_KEYS if k not in info]
    if missing:
        raise ValueError(f"run info lacks {', '.join(missing)}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["clip_id"], r["channel"]))
    write_atomic(run_dir / TRANSCRIPTS, "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    write_atomic(run_dir / RUN_FILE, json.dumps(info, sort_keys=True, indent=1) + "\n")
    return run_dir


def unfinish(run_dir: Path) -> None:
    """Remove run.json and transcripts.jsonl before a run is (re)written, so it reads as unfinished until done."""
    for name in (RUN_FILE, TRANSCRIPTS):
        (Path(run_dir) / name).unlink(missing_ok=True)


def read_run(run_dir: Path) -> tuple[RunInfo, Transcripts]:
    """(info, {(clip_id, channel): (utt_id, text)}).

    Raises FileNotFoundError or ValueError on a missing or malformed run."""
    run_dir = Path(run_dir)
    if not (run_dir / RUN_FILE).is_file():
        raise FileNotFoundError(f"no run at {run_dir} ({RUN_FILE} missing)")
    try:
        raw = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
        info = RunInfo(
            path=run_dir,
            dataset=Path(raw["dataset"]),
            dataset_sha256=str(raw["dataset_sha256"]),
            backend=str(raw["backend"]),
            label=str(raw["label"]),
            representative=bool(raw["representative"]),
            config=str(raw["config"]),
            channels=tuple(raw["channels"]),
            seed=int(raw["seed"]),
            stt_model=str(raw["stt_model"]),
            clips=int(raw["clips"]),
            splits=tuple(sorted(raw.get("splits", SPLITS))),
        )
        transcripts: Transcripts = {}
        for line in (run_dir / TRANSCRIPTS).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            transcripts[(row["clip_id"], row["channel"])] = (row["utt_id"], row["text"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed run at {run_dir}: {exc}") from exc
    return info, transcripts
