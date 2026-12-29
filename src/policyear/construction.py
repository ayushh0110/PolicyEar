"""Construction check for the end-of-turn look-alike (scorer side; reads truth/ and the rendered audio).

vad_end_timeout_short is built as a look-alike: a 600 ms end-of-turn cut that drops only the slot-free closer. This
check says per channel and split whether the cut really does that on the rendered clips. Segment boundaries come
from the renderer's own silence: it joins trimmed segment renders with exact-zero pauses (render.py), so a clip
with k segments has k + 1 zero runs (lead, k - 1 pauses, trail). Each clip goes through apply_channel at the run's
clip seed and then vad.end_of_turn, as the pipeline does; a segment is lost when its end lies past the kept audio.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from policyear.audio import audio_dir, read_clips, read_wav
from policyear.channel import STT_RATE, apply_channel
from policyear.configs import BASE, CONFIGS
from policyear.dataset import Segment, read_truth, read_utterances
from policyear.pipeline import clip_seed
from policyear.vad import end_of_turn

MIN_ZERO_RUN_MS = 100  # shorter than the shortest rendered pause (250 ms), longer than any zero run inside speech
CUT_CASE = "vad_end_timeout_short"
OUTCOMES = ("uncut", "slot_free_only", "slots_lost")


def segment_ends(audio: np.ndarray, segments: Sequence[Segment], sr: int = STT_RATE) -> list[float]:
    """End time in seconds of each truth segment in a rendered clip, from the renderer's exact-zero pauses."""
    zero = np.append(np.insert(audio == 0.0, 0, False), False).astype(np.int8)
    edges = np.flatnonzero(np.diff(zero))
    runs = [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True)
            if e - s >= sr * MIN_ZERO_RUN_MS // 1000]
    if len(runs) != len(segments) + 1:
        raise ValueError(f"{len(runs)} silent runs for {len(segments)} segments: not the renderer's layout")
    return [start / sr for start, _ in runs[1:]]


def cut_outcome(audio16: np.ndarray, segments: Sequence[Segment], channel: str, seed: int, clip_id: str,
                timeout_ms: int) -> tuple[str, int]:
    """(outcome, slot segments lost) for one clip through one channel and end-of-turn timeout."""
    ends = segment_ends(audio16, segments)
    x, sr = apply_channel(audio16, channel, clip_seed(seed, clip_id, channel))
    kept_s = len(end_of_turn(x, sr, timeout_ms)) / sr
    if kept_s >= len(x) / sr:
        return "uncut", 0
    lost = [seg for seg, end in zip(segments, ends, strict=True) if end > kept_s]
    slots = sum(seg.kind == "slot" for seg in lost)
    if slots:
        return "slots_lost", slots
    return ("slot_free_only" if lost else "uncut"), 0


def vad_cut_check(dataset: Path, backend: str, channels: Sequence[str], seeds: Sequence[int] = (0,)) -> dict:
    """{config: {channel: {split: {outcome: clips, 'slot_segments_lost': k}}}} at seed seeds[0] for the base and
    vad_end_timeout_short, plus the base's g711_snr10 range of slot-free cuts over every seed in `seeds`."""
    utterances, truth = read_utterances(dataset), read_truth(dataset)
    clips = read_clips(dataset, backend)
    audio = {c.clip_id: read_wav(audio_dir(dataset, backend) / f"{c.clip_id}.wav") for c in clips}
    timeouts = {BASE.name: BASE.end_of_turn_timeout_ms, CUT_CASE: CONFIGS[CUT_CASE].end_of_turn_timeout_ms}

    def tally(timeout_ms: int, channel: str, seed: int) -> dict[str, dict[str, int]]:
        out = {split: {**dict.fromkeys(OUTCOMES, 0), "slot_segments_lost": 0} for split in ("dev", "heldout")}
        for clip in clips:
            outcome, slots = cut_outcome(audio[clip.clip_id], truth[clip.utt_id].segments, channel, seed,
                                         clip.clip_id, timeout_ms)
            cell = out[utterances[clip.utt_id].split]
            cell[outcome] += 1
            cell["slot_segments_lost"] += slots
        return out

    by_config = {name: {ch: tally(ms, ch, seeds[0]) for ch in channels} for name, ms in timeouts.items()}
    noisy = [tally(BASE.end_of_turn_timeout_ms, "g711_snr10", s) for s in seeds] if "g711_snr10" in channels else []
    base_range = {}
    for split in ("dev", "heldout") if noisy else ():
        counts = [t[split]["slot_free_only"] for t in noisy]
        base_range[split] = [min(counts), max(counts)]
    return {"seed": seeds[0], "timeout_ms": timeouts, "cuts": by_config,
            "base_g711_snr10_slot_free_over_seeds": {"seeds": list(seeds), **base_range}}
