"""Phone channel simulation. Pure functions over float arrays in [-1, 1] (numpy and scipy only).

Inputs are never modified. Randomness comes only from the `seed` argument (numpy default_rng).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

# clean16k   the 16 kHz render, untouched
# g711       16 kHz -> 8 kHz -> G.711 mu-law encode/decode; deterministic
# g711_snr10 g711, then white Gaussian noise at 10 dB SNR (seeded)
# g711_loss2 g711, then 2% packet loss in 20 ms packets with concealment (seeded)
CHANNELS: tuple[str, ...] = ("clean16k", "g711", "g711_snr10", "g711_loss2")
TELEPHONY_RATE = 8000
STT_RATE = 16000
MULAW_BIAS = 0x84
MULAW_CLIP = 32635
GATE_SNR_DB = 10.0
GATE_LOSS_RATE = 0.02
CONCEALMENT_GAIN = 0.5
LOWPASS_ORDER = 8
# Upper end of each mu-law segment after the bias is added (Sun g711.c seg_uend for 16-bit input).
_SEG_END = np.array([0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF, 0x7FFF])


def mulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """ITU-T G.711 mu-law: int16 linear samples -> uint8 codewords (segmented, BIAS 0x84, CLIP 32635)."""
    pcm = np.asarray(pcm, dtype=np.int32)
    mask = np.where(pcm < 0, 0x7F, 0xFF)
    magnitude = np.minimum(np.abs(pcm), MULAW_CLIP) + MULAW_BIAS
    seg = np.searchsorted(_SEG_END, magnitude)
    mantissa = (magnitude >> (seg + 3)) & 0x0F
    return (((seg << 4) | mantissa) ^ mask).astype(np.uint8)


def mulaw_decode(codes: np.ndarray) -> np.ndarray:
    """ITU-T G.711 mu-law: uint8 codewords -> int16 linear samples (0x80 -> 32124, 0x00 -> -32124)."""
    u = ~np.asarray(codes, dtype=np.uint8).astype(np.int32) & 0xFF
    t = (((u & 0x0F) << 3) + MULAW_BIAS) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, MULAW_BIAS - t, t - MULAW_BIAS).astype(np.int16)


def g711_round_trip(x: np.ndarray) -> np.ndarray:
    """Float audio at 8 kHz -> int16 -> mu-law -> int16 -> float."""
    pcm = np.clip(np.round(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int16)
    return mulaw_decode(mulaw_encode(pcm)).astype(np.float64) / 32768.0


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (scipy.signal.resample_poly) with its default anti-alias filter."""
    x = np.asarray(x, dtype=np.float64)
    if sr_in == sr_out:
        return x.copy()
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g)


def add_noise(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """White Gaussian noise scaled so 10*log10(P_signal / P_noise) == snr_db over the whole clip."""
    x = np.asarray(x, dtype=np.float64)
    noise = np.random.default_rng(seed).standard_normal(len(x))
    signal_power, noise_power = np.mean(x**2), np.mean(noise**2)
    if signal_power == 0.0:
        raise ValueError("SNR is undefined for a silent signal")
    return x + noise * np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))


def packet_loss(
    x: np.ndarray, rate: float, seed: int, packet_ms: int = 20, sr: int = TELEPHONY_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """Drop each packet independently with probability `rate`; returns (audio, lost mask per packet).

    Concealment: a lost packet is replaced by the previous output packet times 0.5 (repeated losses keep halving);
    a lost first packet is zeros. Packets that are not lost are bit-identical to the input.
    """
    y = np.array(x, dtype=np.float64)
    size = sr * packet_ms // 1000
    lost = np.random.default_rng(seed).random(len(y) // size) < rate
    for i in np.flatnonzero(lost):
        block = slice(i * size, (i + 1) * size)
        y[block] = 0.0 if i == 0 else CONCEALMENT_GAIN * y[(i - 1) * size : i * size]
    return y, lost


def lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 8th-order Butterworth low-pass (scipy.signal.butter + sosfiltfilt)."""
    sos = butter(LOWPASS_ORDER, cutoff_hz, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def apply_channel(x16: np.ndarray, name: str, seed: int) -> tuple[np.ndarray, int]:
    """Run a 16 kHz render through a named channel; returns (audio, sample rate): 16000 for clean16k, else 8000."""
    if name == "clean16k":
        return np.array(x16, dtype=np.float64), STT_RATE
    if name not in CHANNELS:
        raise ValueError(f"unknown channel {name!r}; known: {', '.join(CHANNELS)}")
    phone = g711_round_trip(resample(x16, STT_RATE, TELEPHONY_RATE))
    if name == "g711_snr10":
        phone = add_noise(phone, GATE_SNR_DB, seed)
    elif name == "g711_loss2":
        phone = packet_loss(phone, GATE_LOSS_RATE, seed)[0]
    return np.clip(phone, -1.0, 1.0), TELEPHONY_RATE
