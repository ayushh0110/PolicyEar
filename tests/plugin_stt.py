"""A toy external STT for tests/test_external_backend.py: the fixture's tone decoder behind the adapter protocol."""

from __future__ import annotations

import numpy as np

from policyear.backends import DecodeOptions
from policyear.backends.fixture import FixtureSTT


class ToySTT:
    name = "toy"
    model = "toy-1"
    supports_beam = False
    supports_prompt = False

    def __init__(self) -> None:
        self._inner = FixtureSTT()

    def transcribe(self, audio: np.ndarray, sample_rate: int, options: DecodeOptions) -> str:
        return self._inner.transcribe(audio, sample_rate, options)

    def decode_signature(self, cpu_threads: int) -> str:
        return "toy-1"


def factory() -> ToySTT:
    return ToySTT()


def broken() -> object:
    return object()
