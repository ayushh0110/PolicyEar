"""Renderer (generator side): truth segments -> 16 kHz mono clips through a TTS backend.

Each segment is rendered separately, trimmed of the silence the TTS engine puts at its own edges (trim_edges), and
joined with silence of its pause_after_ms, so the pauses in the audio are the ones in truth/ (the end-of-turn
cases depend on them); 300 ms of silence lead and trail every clip. Writes <dataset>/audio/<backend>/plan.jsonl
(the clips it will render), <clip_id>.wav (16-bit PCM, 16 kHz), and last clips.jsonl ({clip_id, utt_id, voice,
rate}), which is what the pipeline reads.
clip_id is 12 random hex digits from the seeded RNG.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np

from policyear.audio import CLIPS_FILE, PLAN_FILE, SAMPLE_RATE, Clip, audio_dir, write_atomic, write_clips, write_wav
from policyear.backends import TTSBackend, get_backends, worker_pool, worker_threads
from policyear.dataset import Truth, Utterance, dataset_sha256, read_truth, read_utterances

LEAD_TRAIL_MS = 300
# Kokoro-82M pads each render with 250 to 400 ms of near-silence before the speech and 350 to 650 ms after it
# (measured on af_heart and am_michael, Dec 25: still 300 to 500 ms at -60 dB below the loudest 10 ms frame).
# Left in, every 250 to 450 ms pause in truth/ became about 1.0 to 1.3 s in the audio and the base pipeline's
# 1,200 ms end-of-turn cut most clips after their first segment. Frames more than EDGE_FLOOR_DB below the
# segment's loudest frame at either edge are the engine's padding; EDGE_MARGIN_MS of it is kept so a soft onset
# or a trailing fricative (20 to 35 dB below the vowels) is not clipped.
EDGE_FLOOR_DB = -50.0
EDGE_MARGIN_MS = 20
EDGE_FRAME_MS = 10


def trim_edges(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """audio without the quiet frames at its start and end (all but EDGE_MARGIN_MS of them); a render with no
    frame (all silent, or too short to frame) comes back unchanged."""
    x = np.asarray(audio, dtype=np.float32)
    frame = sr * EDGE_FRAME_MS // 1000
    count = len(x) // frame
    if count == 0:
        return x
    frames = x[: count * frame].astype(np.float64).reshape(count, frame)
    level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    loud = np.flatnonzero(level > level.max() + EDGE_FLOOR_DB)
    margin = sr * EDGE_MARGIN_MS // 1000
    return x[max(0, loud[0] * frame - margin) : min(len(x), (loud[-1] + 1) * frame + margin)]


def render_settings(tts: TTSBackend) -> dict[str, object]:
    """What besides the clip list decides the audio: the TTS signature and the trim and padding constants. The first
    line of plan.jsonl, so a plan from another engine version or other trim settings is not resumed."""
    return {"tts": tts.signature(), "lead_trail_ms": LEAD_TRAIL_MS, "edge_floor_db": EDGE_FLOOR_DB,
            "edge_margin_ms": EDGE_MARGIN_MS, "edge_frame_ms": EDGE_FRAME_MS}


def render_utterance(truth: Truth, tts: TTSBackend, voice: str, rate: float) -> np.ndarray:
    pad = np.zeros(SAMPLE_RATE * LEAD_TRAIL_MS // 1000, dtype=np.float32)
    parts = [pad]
    for seg in truth.segments:
        parts.append(trim_edges(tts.render(seg.text, voice, rate), tts.sample_rate))
        parts.append(np.zeros(SAMPLE_RATE * seg.pause_after_ms // 1000, dtype=np.float32))
    parts.append(pad)
    return np.concatenate(parts)


def render_dataset(
    dataset_dir: Path,
    backend: str,
    voices: Sequence[str] | None = None,
    rates: Sequence[float] | None = None,
    utts: int | None = None,
    workers: int = 1,
    alternate_voices: bool = False,
) -> Path:
    """Render every utterance (or the first `utts` per split) for each voice x rate; returns the audio dir.

    alternate_voices: one clip per utterance and rate instead, the voices taking turns over each split's utterances
    in utt_id order (both voices stay in the set at the cost of one clip per utterance).

    Resumable: the planned clips go to plan.jsonl first; a wav already there for the same plan is kept (each is
    written whole through a temporary file), a different plan removes every wav first, and clips.jsonl, which the
    pipeline reads, is written last."""
    dataset_dir = Path(dataset_dir)
    tts, _ = get_backends(backend)
    voices = tuple(voices or tts.voices)
    rates = tuple(rates or tts.rates)
    unknown = [v for v in voices if v not in tts.voices] + [str(r) for r in rates if r not in tts.rates]
    if unknown:
        raise ValueError(f"{backend} backend has no voice or rate {', '.join(unknown)}")
    clips = _plan(dataset_dir, backend, _choose(read_utterances(dataset_dir), utts), voices, rates, alternate_voices)
    out = audio_dir(dataset_dir, backend)
    out.mkdir(parents=True, exist_ok=True)
    (out / CLIPS_FILE).unlink(missing_ok=True)
    for partial in out.glob("*.tmp"):
        partial.unlink()
    plan_text = json.dumps({"render": render_settings(tts)}, sort_keys=True) + "\n"
    plan_text += "".join(json.dumps(asdict(c), sort_keys=True) + "\n" for c in clips)
    plan = out / PLAN_FILE
    if not plan.is_file() or plan.read_text(encoding="utf-8") != plan_text:
        for stale in out.glob("*.wav"):
            stale.unlink()
        write_atomic(plan, plan_text)
    todo = [c for c in clips if not (out / f"{c.clip_id}.wav").is_file()]
    jobs = [(str(dataset_dir), backend, c.clip_id, c.utt_id, c.voice, c.rate, str(out)) for c in todo]
    if tts.stateful:
        # A spawned process per clip: its audio then depends on its own text, voice and rate only, not on which
        # clips a worker rendered before it or on anything this process synthesised.
        with worker_pool(workers, worker_threads(workers), max_tasks_per_child=1) as pool:
            list(pool.map(_render_job, jobs))
    elif workers > 1:
        with worker_pool(workers, worker_threads(workers)) as pool:
            list(pool.map(_render_job, jobs, chunksize=4))
    else:
        for job in jobs:
            _render_job(job)
    write_clips(out, clips)
    return out


def _plan(dataset_dir: Path, backend: str, chosen: list[str], voices: tuple[str, ...], rates: tuple[float, ...],
          alternate: bool) -> list[Clip]:
    """The clips to render, with ids from a random stream seeded by the dataset and backend."""
    utterances = read_utterances(dataset_dir)
    turn: dict[str, int] = {}
    pairs: list[tuple[str, tuple[str, ...]]] = []
    for utt_id in chosen:  # sorted by utt_id
        if alternate:
            split = utterances[utt_id].split
            k = turn.get(split, 0)
            turn[split] = k + 1
            pairs.append((utt_id, (voices[k % len(voices)],)))
        else:
            pairs.append((utt_id, voices))
    rng = random.Random(f"render:{dataset_sha256(dataset_dir)}:{backend}")
    clips: list[Clip] = []
    used: set[str] = set()
    for utt_id, utt_voices in pairs:
        for voice in utt_voices:
            for rate in rates:
                clip_id = f"{rng.getrandbits(48):012x}"
                while clip_id in used:
                    clip_id = f"{rng.getrandbits(48):012x}"
                used.add(clip_id)
                clips.append(Clip(clip_id, utt_id, voice, rate))
    return clips


def _choose(utterances: dict[str, Utterance], utts: int | None) -> list[str]:
    ids = sorted(utterances)
    if utts is None:
        return ids
    by_split: dict[str, list[str]] = {}
    for utt_id in ids:
        by_split.setdefault(utterances[utt_id].split, []).append(utt_id)
    return sorted(uid for split_ids in by_split.values() for uid in split_ids[:utts])


@cache
def _assets(dataset: str, backend: str) -> tuple[dict[str, Truth], TTSBackend]:
    """Truth and a TTS engine, loaded once per process (worker processes each load their own)."""
    return read_truth(Path(dataset)), get_backends(backend)[0]


def _render_job(job: tuple[str, str, str, str, str, float, str]) -> None:
    dataset, backend, clip_id, utt_id, voice, rate, out = job
    truth, tts = _assets(dataset, backend)
    path = Path(out) / f"{clip_id}.wav"
    tmp = path.with_name(path.name + ".tmp")
    write_wav(tmp, render_utterance(truth[utt_id], tts, voice, rate))
    os.replace(tmp, path)
