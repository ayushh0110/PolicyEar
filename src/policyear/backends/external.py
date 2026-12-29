"""Your own STT behind PolicyEar: the plug-in path.

PolicyEar needs one thing from an STT: text for a 16 kHz mono clip. Write a factory that returns an object with
the attributes and two methods below (the STTBackend protocol in backends/__init__.py), and name it with
`--backend external --stt-model package.module:factory` (or the POLICYEAR_EXTERNAL_STT variable). The clips are the
reference renders (Kokoro, `audio/reference/` of the dataset), sent through the same channels, VAD stages and
post-processors as every other backend, so the gate compares your base and candidate on exactly the same input.

    class AcmeSTT:
        name = "acme"                 # goes into every cache key and run.json
        model = "phone-v3"            # the model or endpoint version you are testing
        supports_beam = False         # True only if options.beam ("default" / "narrow") changes your decode
        supports_prompt = True        # True only if you send options.prompt (the carrier vocabulary) on

        def transcribe(self, audio, sample_rate, options):   # float32 numpy array, always 16000
            return acme_client.recognise(audio, rate=sample_rate, phrases=options.prompt)

        def decode_signature(self, cpu_threads):
            return "acme phone-v3 2026-12"    # anything else that decides the text; outputs are resumed on it

    def factory():
        return AcmeSTT()

The factory runs once per process (workers are spawned), so open clients there, not at import. examples/adapter/
holds a runnable adapter around faster-whisper.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

import numpy as np

from policyear.backends import BackendUnavailable, STTBackend

ENV = "POLICYEAR_EXTERNAL_STT"
REQUIRED = ("name", "model", "supports_beam", "supports_prompt", "transcribe", "decode_signature")


class NoRender:
    """The external backend's TTS side: it renders nothing and decodes the reference renders instead."""

    name = "none"
    sample_rate = 16000
    voices: tuple[str, ...] = ()
    rates: tuple[float, ...] = (1.0,)
    stateful = False

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        raise BackendUnavailable("the external backend renders nothing: render with --backend reference, then "
                                 "transcribe with --backend external")

    def signature(self) -> str:
        return self.name


def load_external(spec: str | None) -> STTBackend:
    """The STT that `module:factory` (or POLICYEAR_EXTERNAL_STT) returns, checked for the protocol's members."""
    spec = spec or os.environ.get(ENV)
    if not spec or ":" not in spec:
        raise BackendUnavailable(f"the external backend needs --stt-model package.module:factory (or {ENV})")
    module_name, _, attr = spec.partition(":")
    try:
        factory: Any = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise BackendUnavailable(f"cannot load the external STT {spec!r}: {exc}") from exc
    stt = factory()
    missing = [m for m in REQUIRED if not hasattr(stt, m)]
    if missing:
        raise BackendUnavailable(f"the external STT from {spec!r} lacks {', '.join(missing)}")
    return stt
