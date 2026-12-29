"""PocketSphinx decodes must not depend on which clips a worker decoded before (live CMN would make them)."""

from __future__ import annotations

import importlib.util

import pytest

from policyear.backends import DecodeOptions, get_backends

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pocketsphinx") is None or importlib.util.find_spec("espeakng_loader") is None,
    reason="sandbox extra not installed",
)


def test_decodes_do_not_depend_on_order():
    tts, stt = get_backends("sandbox")
    a = tts.render("my zip code is zero two one three nine", "en-us", 1.0)
    b = tts.render("the deductible is five hundred dollars", "en-us+m3", 1.15)
    first = stt.transcribe(a, 16000, DecodeOptions())
    stt.transcribe(b, 16000, DecodeOptions())
    assert stt.transcribe(a, 16000, DecodeOptions()) == first
    _, fresh = get_backends("sandbox")
    assert fresh.transcribe(a, 16000, DecodeOptions()) == first


def test_a_rendered_clip_does_not_depend_on_what_was_synthesised_before(tmp_path):
    from policyear.audio import audio_dir
    from policyear.generate import generate_dataset
    from policyear.render import render_dataset

    ds = generate_dataset(tmp_path / "ds", n=2, seed=0).root
    render_dataset(ds, "sandbox", voices=("en-us",), rates=(1.0,), workers=2)
    first = {p.name: p.read_bytes() for p in audio_dir(ds, "sandbox").glob("*.wav")}
    tts, _ = get_backends("sandbox")
    tts.render("something else entirely, said in this process first", "en-us+m3", 1.15)
    render_dataset(ds, "sandbox", voices=("en-us",), rates=(1.0,), workers=1)
    second = {p.name: p.read_bytes() for p in audio_dir(ds, "sandbox").glob("*.wav")}
    assert first and first == second


def test_decode_order_does_not_change_any_transcript():
    """Four noisy clips on one engine, in order and in reverse, each equal to its decode on a new engine. With one
    Decoder shared across clips (before the fresh-decoder fix) three of the four reverse-order transcripts differed,
    so a worker's schedule changed sandbox transcripts."""
    import numpy as np

    tts, stt = get_backends("sandbox")
    texts = ("my zip code is six oh six one four", "the policy number is K L four zero seven one",
             "my date of birth is march third nineteen fifty eight", "deductible five hundred dollars please")
    rng = np.random.default_rng(0)
    clips = []
    for text in texts:
        audio = tts.render(text, "en-us", 1.0)
        clips.append(audio + rng.normal(0.0, 0.02, audio.shape).astype(np.float32))
    alone = [get_backends("sandbox")[1].transcribe(c, 16000, DecodeOptions()) for c in clips]
    forward = [stt.transcribe(c, 16000, DecodeOptions()) for c in clips]
    backward = [stt.transcribe(c, 16000, DecodeOptions()) for c in reversed(clips)][::-1]
    assert forward == alone
    assert backward == alone
