"""An external STT for `policyear --backend external`: faster-whisper behind the adapter protocol.

Replace the body of transcribe() with a call to your own recogniser. Run from the package directory:

    PYTHONPATH=src:examples/adapter python -m policyear transcribe --dataset measure/dataset --backend external \
        --stt-model whisper_adapter:factory --config base --channels g711_snr10,g711_loss2 --split heldout \
        --out build/external-base

WHISPER_MODEL picks the model (default base.en), so a candidate run is the same command with another value.
"""

from __future__ import annotations

import os

import numpy as np


class WhisperSTT:
    name = "faster-whisper-adapter"
    supports_beam = True
    supports_prompt = True

    def __init__(self, model: str) -> None:
        from faster_whisper import WhisperModel

        self.model = model
        self._engine = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray, sample_rate: int, options) -> str:  # options: policyear DecodeOptions
        if sample_rate != 16000:
            raise ValueError(f"16 kHz only, got {sample_rate}")
        segments, _ = self._engine.transcribe(audio, language="en", beam_size=1 if options.beam == "narrow" else 5,
                                              initial_prompt=options.prompt, temperature=0.0,
                                              condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()

    def decode_signature(self, cpu_threads: int) -> str:
        import faster_whisper

        return f"faster-whisper=={faster_whisper.__version__}|{self.model}|int8|threads {cpu_threads}"


def factory() -> WhisperSTT:
    return WhisperSTT(os.environ.get("WHISPER_MODEL", "base.en"))
