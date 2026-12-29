"""The pauses in a rendered clip are the ones in truth/, so the base pipeline's 1,200 ms end-of-turn never cuts a
clip and the 600 ms look-alike cuts only the closer.

The first measurement on Kokoro-82M (Dec 25) found every base-run clip cut, most after the first segment: Kokoro
pads each render with about 0.35 s of near-silence before the speech and 0.5 s after it, so a 330 ms pause in truth/
was about 1.1 s in the audio. _PaddedTTS below reproduces those measured edges on speech-like bursts; the last test
runs the same check on the real Kokoro where it is installed (the reference venv).
"""

from __future__ import annotations

import hashlib
import importlib.util

import numpy as np
import pytest

from policyear.audio import SAMPLE_RATE
from policyear.backends.fixture import FixtureTTS
from policyear.channel import apply_channel
from policyear.configs import BASE, CONFIGS
from policyear.dataset import Truth, read_truth
from policyear.generate import generate_dataset
from policyear.render import LEAD_TRAIL_MS, render_utterance, trim_edges
from policyear.vad import end_of_turn

SR = SAMPLE_RATE
SHORT_MS = CONFIGS["vad_end_timeout_short"].end_of_turn_timeout_ms
LEAD_PAD_MS, TRAIL_PAD_MS = 350, 500  # Kokoro af_heart / am_michael, -50 dB below the loudest frame
PAD_DB = -75.0  # the padding is not digital zero: low noise, as in Kokoro's renders
MS_PER_CHAR = 55


class _PaddedTTS:
    """Speech-like audio for a text: syllables of noise with soft onsets, 60 to 120 ms dips between words (well
    under any pause the VAD splits on), a 60 ms fricative tail, then the engine's padding at both edges."""

    name = "padded-fake"
    sample_rate = SR
    voices: tuple[str, ...] = ("v",)
    rates: tuple[float, ...] = (1.0,)
    stateful = False

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big"))
        parts = [10 ** (PAD_DB / 20) * rng.standard_normal(SR * LEAD_PAD_MS // 1000)]
        for word in text.split():
            n = SR * max(120, MS_PER_CHAR * len(word)) // 1000
            envelope = np.sin(np.linspace(0, np.pi, n)) ** 0.5
            parts.append(0.2 * envelope * rng.standard_normal(n))
            parts.append(10 ** (-45 / 20) * rng.standard_normal(SR * int(rng.integers(60, 120)) // 1000))
        parts.append(10 ** (-30 / 20) * rng.standard_normal(SR * 60 // 1000))
        parts.append(10 ** (PAD_DB / 20) * rng.standard_normal(SR * TRAIL_PAD_MS // 1000))
        return np.concatenate(parts).astype(np.float32)

    def signature(self) -> str:
        return self.name


@pytest.fixture(scope="module")
def truths(tmp_path_factory: pytest.TempPathFactory) -> list[Truth]:
    root = generate_dataset(tmp_path_factory.mktemp("ds") / "ds", n=20, seed=0).root
    return list(read_truth(root).values())


def _closer_start_s(truth: Truth, tts: _PaddedTTS, trim: bool) -> float:
    """Where the closer's audio begins in render_utterance's output (or in the untrimmed join)."""
    samples = SR * LEAD_TRAIL_MS // 1000
    for seg in truth.segments[:-1]:
        audio = tts.render(seg.text, "v", 1.0)
        samples += len(trim_edges(audio) if trim else audio) + SR * seg.pause_after_ms // 1000
    return samples / SR


def _untrimmed(truth: Truth, tts: _PaddedTTS) -> np.ndarray:
    """The first renderer: segments joined as the engine returned them."""
    pad = np.zeros(SR * LEAD_TRAIL_MS // 1000, dtype=np.float32)
    parts = [pad]
    for seg in truth.segments:
        parts += [tts.render(seg.text, "v", 1.0), np.zeros(SR * seg.pause_after_ms // 1000, dtype=np.float32)]
    return np.concatenate([*parts, pad])


def test_trim_edges_removes_the_engines_padding_and_keeps_the_speech():
    tts = _PaddedTTS()
    raw = tts.render("my zip code is oh two one three nine", "v", 1.0)
    trimmed = trim_edges(raw)
    removed_ms = (len(raw) - len(trimmed)) * 1000 / SR
    assert LEAD_PAD_MS + TRAIL_PAD_MS - 60 <= removed_ms <= LEAD_PAD_MS + TRAIL_PAD_MS, removed_ms
    assert np.count_nonzero(np.abs(trimmed) > 0.01) == np.count_nonzero(np.abs(raw) > 0.01)  # every loud sample


def test_trim_edges_leaves_fixture_tones_and_silent_audio_unchanged():
    tones = FixtureTTS().render("zip 02139", "tone", 1.0)
    assert np.array_equal(trim_edges(tones), tones)
    silent = np.zeros(SR // 2, dtype=np.float32)
    assert np.array_equal(trim_edges(silent), silent)


def test_rendered_clip_length_is_speech_plus_truth_pauses(truths: list[Truth]):
    tts = _PaddedTTS()
    for truth in truths:
        clip = render_utterance(truth, tts, "v", 1.0)
        speech = sum(len(trim_edges(tts.render(s.text, "v", 1.0))) for s in truth.segments)
        pauses = sum(SR * s.pause_after_ms // 1000 for s in truth.segments) + 2 * SR * LEAD_TRAIL_MS // 1000
        assert len(clip) == speech + pauses, truth.utt_id


@pytest.mark.parametrize("channel", ["clean16k", "g711_loss2"])
def test_base_end_of_turn_keeps_every_clip_whole_and_the_short_timeout_cuts_only_the_closer(
    truths: list[Truth], channel: str
):
    tts = _PaddedTTS()
    for truth in truths:
        x, sr = apply_channel(render_utterance(truth, tts, "v", 1.0), channel, 0)
        assert len(end_of_turn(x, sr, BASE.end_of_turn_timeout_ms)) == len(x), (truth.utt_id, channel)
        kept_s = len(end_of_turn(x, sr, SHORT_MS)) / sr
        assert kept_s < _closer_start_s(truth, tts, trim=True), (truth.utt_id, "the closer should be cut")
        before_pause = _closer_start_s(truth, tts, trim=True) - truth.segments[-2].pause_after_ms / 1000
        assert kept_s >= before_pause, (truth.utt_id, channel, "cut before the pause that precedes the closer")


def test_without_the_trim_the_base_end_of_turn_cuts_mid_utterance(truths: list[Truth]):
    """What the first measurement found, reproduced: the engine's padding stretches every pause past 1,200 ms."""
    tts = _PaddedTTS()
    cut_early = 0
    for truth in truths:
        x = _untrimmed(truth, tts)
        if len(end_of_turn(x, SR, BASE.end_of_turn_timeout_ms)) / SR < _closer_start_s(truth, tts, trim=False):
            cut_early += 1
    assert cut_early >= 0.9 * len(truths), cut_early


def _kokoro_ready() -> bool:
    if importlib.util.find_spec("kokoro") is None:
        return False
    from policyear.backends.reference import missing_requirements

    return not missing_requirements(("base.en",))


@pytest.mark.skipif(not _kokoro_ready(), reason="needs the reference venv with Kokoro-82M cached (MEASURE.md)")
def test_kokoro_renders_keep_truth_pauses_so_the_base_never_cuts(truths: list[Truth]):
    from policyear.backends.reference import KokoroTTS

    tts = KokoroTTS()
    for truth in truths[:3]:
        for voice in tts.voices:
            x = render_utterance(truth, tts, voice, 1.0)
            for channel in ("clean16k", "g711_loss2"):
                y, sr = apply_channel(x, channel, 0)
                assert len(end_of_turn(y, sr, BASE.end_of_turn_timeout_ms)) == len(y), (truth.utt_id, voice)

