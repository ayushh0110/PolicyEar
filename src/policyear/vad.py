"""Energy VAD used by the pipeline's VAD stages (system-under-test side). Pure functions."""

from __future__ import annotations

import numpy as np

FRAME_MS = 10


def speech_segments(x: np.ndarray, sr: int, min_pause_ms: int = 250) -> list[tuple[int, int]]:
    """[start, end) sample ranges of speech, split wherever a pause of at least min_pause_ms lies between them.

    Frame energy over 10 ms frames, threshold halfway (in dB) between the clip's 10th- and 90th-percentile frame
    energies, so it works on noisy channels without a fixed level.
    """
    frame = sr * FRAME_MS // 1000
    count = len(x) // frame
    if count == 0:
        return []
    frames = np.asarray(x[: count * frame], dtype=np.float64).reshape(count, frame)
    level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    threshold = (np.percentile(level, 10) + np.percentile(level, 90)) / 2
    active = np.append(level > threshold, False)
    raw: list[tuple[int, int]] = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        elif not on and start is not None:
            raw.append((start * frame, i * frame))
            start = None
    min_gap = sr * min_pause_ms // 1000
    merged: list[tuple[int, int]] = []
    for seg in raw:
        if merged and seg[0] - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)
    return merged


def clip_onsets(x: np.ndarray, sr: int, clip_ms: int = 250, min_pause_ms: int = 250) -> np.ndarray:
    """Zero the first clip_ms of every speech segment (a VAD that opens late). Length unchanged."""
    y = np.array(x, dtype=np.float64)
    clip = sr * clip_ms // 1000
    for start, end in speech_segments(y, sr, min_pause_ms):
        y[start : min(start + clip, end)] = 0.0
    return y


def end_of_turn(x: np.ndarray, sr: int, timeout_ms: int) -> np.ndarray:
    """End-of-turn detector: at the first pause of at least timeout_ms after speech starts, keep audio up to the end
    of the speech before it plus timeout_ms (when the detector fires) and drop the rest. No such pause: unchanged.
    Silence after the last speech counts as a pause."""
    y = np.array(x, dtype=np.float64)
    segments = speech_segments(y, sr, min_pause_ms=timeout_ms)
    timeout = sr * timeout_ms // 1000
    if not segments:
        return y
    first_end = segments[0][1]
    if len(segments) > 1 or len(y) - first_end >= timeout:
        return y[: first_end + timeout]
    return y
