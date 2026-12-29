"""Rendered audio on disk, shared by the renderer (which writes it) and the pipeline (which reads it).

<dataset>/audio/<backend>/clips.jsonl   {clip_id, utt_id, voice, rate}, one line per clip; written last, so a
                                        render that was interrupted has none and cannot be transcribed
<dataset>/audio/<backend>/plan.jsonl    the same lines, written first (render resumes against it)
<dataset>/audio/<backend>/<clip_id>.wav 16-bit PCM mono at 16 kHz
Holds no text and no slot values, so the pipeline may read it.
"""

from __future__ import annotations

import json
import os
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CLIPS_FILE = "clips.jsonl"
PLAN_FILE = "plan.jsonl"


@dataclass(frozen=True)
class Clip:
    clip_id: str
    utt_id: str
    voice: str
    rate: float


def write_atomic(path: Path, text: str) -> None:
    """Write text to path through a temporary file in the same directory, so the file is whole or absent."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# The external backend renders nothing: it decodes the reference renders (Kokoro) with the user's own STT.
AUDIO_OF = {"external": "reference"}


def audio_dir(dataset_dir: Path, backend: str) -> Path:
    return Path(dataset_dir) / "audio" / AUDIO_OF.get(backend, backend)


def write_clips(directory: Path, clips: list[Clip]) -> None:
    rows = [{"clip_id": c.clip_id, "utt_id": c.utt_id, "voice": c.voice, "rate": c.rate} for c in clips]
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    write_atomic(directory / CLIPS_FILE, text)


def read_clips(dataset_dir: Path, backend: str) -> list[Clip]:
    path = audio_dir(dataset_dir, backend) / CLIPS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {backend} renders at {path.parent}; run `policyear render` first")
    clips = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        clips.append(Clip(row["clip_id"], row["utt_id"], row["voice"], float(row["rate"])))
    return clips


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def read_wav(path: Path) -> np.ndarray:
    """float32 samples in [-1, 1] from a 16-bit mono 16 kHz file written by write_wav."""
    with wave.open(str(path), "rb") as src:
        if src.getframerate() != SAMPLE_RATE or src.getnchannels() != 1 or src.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit mono {SAMPLE_RATE} Hz")
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / np.float32(32768.0)
