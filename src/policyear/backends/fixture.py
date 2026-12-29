"""Tone-modem fixture backend.

TTS: lower-case the text, drop characters outside ALPHABET, and emit one 40 ms sine per character at
FREQS[ALPHABET.index(ch)] (400 to 3,300 Hz, evenly spaced), amplitude 0.5, silence for segment pauses.
STT: find tone runs by energy, read each 40 ms symbol's FFT peak, map to the nearest frequency; a symbol whose
RMS is below SILENCE_RMS, or whose spectral peak is under PEAK_TO_MEDIAN times the median FFT bin magnitude
(noise, not a tone), is silence and emits nothing. Exact on clean16k and g711 renders; channels and pipeline
bugs damage it the way they damage tones (the 2.5 kHz low-pass silences the top of the map: digits and "'").
"""

from __future__ import annotations

import numpy as np

from policyear.backends import DecodeOptions, require_16k

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789'"
FREQS = np.linspace(400.0, 3300.0, len(ALPHABET))
SYMBOL_MS = 40
AMPLITUDE = 0.5
SILENCE_RMS = 0.05
PEAK_TO_MEDIAN = 10.0
SR = 16000
SYMBOL = SR * SYMBOL_MS // 1000  # 640 samples
ENVELOPE_HOP = 16  # 1 ms frames for run onsets
EDGE = SYMBOL // 8  # samples skipped at each symbol edge, where filters smear neighbouring tones
FFT_SIZE = 8192  # zero-padded, so the 78 Hz tone spacing spans about 40 bins
MIN_CONTRAST_DB = 6.0


class FixtureTTS:
    name: str = "fixture"
    sample_rate: int = SR
    voices: tuple[str, ...] = ("tone",)
    rates: tuple[float, ...] = (1.0,)
    stateful: bool = False

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        t = np.arange(SYMBOL) / SR
        tones = [AMPLITUDE * np.sin(2 * np.pi * FREQS[ALPHABET.index(ch)] * t) for ch in text.lower() if ch in ALPHABET]
        return np.concatenate(tones).astype(np.float32) if tones else np.zeros(0, dtype=np.float32)

    def signature(self) -> str:
        return f"tone-modem|{ALPHABET!r}|{SYMBOL_MS} ms|amplitude {AMPLITUDE}"


class FixtureSTT:
    name: str = "fixture"
    model: str = "tone-modem"
    supports_beam: bool = False
    supports_prompt: bool = False

    def transcribe(self, audio: np.ndarray, sample_rate: int, options: DecodeOptions) -> str:
        require_16k(sample_rate)
        x = np.asarray(audio, dtype=np.float64)
        runs = [_read_run(x[start:end]) for start, end in _tone_runs(x)]
        return " ".join(" ".join(run for run in runs if run.strip()).split())

    def decode_signature(self, cpu_threads: int) -> str:
        """numpy only, single-threaded arithmetic: the thread count does not enter."""
        return (f"tone-modem|{ALPHABET!r}|{SYMBOL_MS} ms|silence {SILENCE_RMS}|peak {PEAK_TO_MEDIAN}|"
                f"fft {FFT_SIZE}|edge {EDGE}|contrast {MIN_CONTRAST_DB} dB")


def _tone_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of stretches whose 1 ms energy is above SILENCE_RMS and, when the clip has quiet stretches
    (pauses: at least MIN_CONTRAST_DB below its loud frames), above the dB midpoint between quiet and loud, so
    pauses filled with channel noise still split the runs."""
    frames = len(x) // ENVELOPE_HOP
    if frames == 0:
        return []
    energy = np.mean(x[: frames * ENVELOPE_HOP].reshape(frames, ENVELOPE_HOP) ** 2, axis=1)
    level = 10 * np.log10(energy + 1e-12)
    quiet, loud = np.percentile(level, 10), np.percentile(level, 90)
    threshold = 20 * np.log10(SILENCE_RMS)
    if loud - quiet >= MIN_CONTRAST_DB:
        threshold = max(threshold, (quiet + loud) / 2)
    active = level > threshold
    runs, start = [], None
    for i, on in enumerate(np.append(active, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((start * ENVELOPE_HOP, i * ENVELOPE_HOP))
            start = None
    return runs


def _read_run(run: np.ndarray) -> str:
    chars = []
    window = np.hanning(SYMBOL - 2 * EDGE)
    freqs = np.fft.rfftfreq(FFT_SIZE, 1 / SR)
    for k in range(int(round(len(run) / SYMBOL))):
        symbol = run[k * SYMBOL + EDGE : (k + 1) * SYMBOL - EDGE]
        if len(symbol) < SYMBOL - 2 * EDGE or np.sqrt(np.mean(symbol**2)) < SILENCE_RMS:
            continue
        spectrum = np.abs(np.fft.rfft(symbol * window, FFT_SIZE))
        peak = int(np.argmax(spectrum))
        if spectrum[peak] < PEAK_TO_MEDIAN * np.median(spectrum):
            continue
        chars.append(ALPHABET[int(np.argmin(np.abs(FREQS - freqs[peak])))])
    return "".join(chars)
