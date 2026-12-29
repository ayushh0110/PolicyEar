"""Speech backends behind two small protocols.

fixture    deterministic tone modem for unit tests (each character is a 40 ms tone); not speech
sandbox    eSpeak NG (espeakng-loader, ctypes) + PocketSphinx (bundled en-us model); runs on PyPI-only machines
reference  Kokoro-82M + faster-whisper tiny.en / base.en / small.en; needs Hugging Face weights
external   your own STT (backends/external.py) on the reference renders; --stt-model names it as module:factory
"""

from __future__ import annotations

import importlib.metadata
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

BACKENDS: tuple[str, ...] = ("fixture", "sandbox", "reference", "external")
SANDBOX_LABEL = "sandbox engines, not representative of production STT"
FIXTURE_LABEL = "fixture backend (tone modem), not speech"
REFERENCE_LABEL = "reference engines: Kokoro-82M TTS, faster-whisper STT"
EXTERNAL_LABEL = "Kokoro-82M renders, external STT: synthetic speech, not production audio"
LABELS = {"fixture": FIXTURE_LABEL, "sandbox": SANDBOX_LABEL, "reference": REFERENCE_LABEL, "external": EXTERNAL_LABEL}
REFERENCE_STT_MODELS: tuple[str, ...] = ("tiny.en", "base.en", "small.en")  # faster-whisper *.en
WHISPER_BEAM_SIZE = {"default": 5, "narrow": 1}  # faster-whisper beam_size for DecodeOptions.beam (beam_narrow)
# Threads each engine may use: faster-whisper's cpu_threads and torch's intra-op threads (Kokoro). Unset or 0 leaves
# the engines' defaults (CTranslate2 4, torch one per core), which is right for one process.
CPU_THREADS = "POLICYEAR_CPU_THREADS"
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class BackendUnavailable(RuntimeError):
    """A backend's packages or weights are missing; the message says what to install or fetch."""


@dataclass(frozen=True)
class DecodeOptions:
    beam: Literal["default", "narrow"] = "default"  # reference: beam_size 5 / 1; sandbox: pocketsphinx beam/wbeam
    prompt: str | None = None                       # vocabulary prompt; only backends with supports_prompt use it


class TTSBackend(Protocol):
    name: str
    sample_rate: int            # always 16000: backends resample their native output
    voices: tuple[str, ...]     # two voices
    rates: tuple[float, ...]    # two speaking-rate multipliers, 1.0 first
    stateful: bool              # output depends on earlier calls in the process: render each clip in a fresh one

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        """float32 mono at 16 kHz in [-1, 1]."""
        ...

    def signature(self) -> str:
        """Everything besides text, voice and rate that decides the audio (engine and package versions, weights,
        fixed settings), so a render plan made with another engine is never resumed."""
        ...



class STTBackend(Protocol):
    name: str
    model: str
    supports_beam: bool
    supports_prompt: bool

    def transcribe(self, audio: np.ndarray, sample_rate: int, options: DecodeOptions) -> str:
        """Text for one clip. sample_rate is what the caller declares; backends accept only 16000 and trust it."""
        ...

    def decode_signature(self, cpu_threads: int) -> str:
        """Everything besides the samples, the declared rate and DecodeOptions that decides the text (package
        versions, weights revision, fixed decode settings, and the threads the decoding process uses; 0 = the
        engine's default), so a resumed run never takes an output decoded another way."""
        ...



def get_backends(name: str, stt_model: str | None = None) -> tuple[TTSBackend, STTBackend]:
    """(TTS, STT) for a backend set. Raises BackendUnavailable when its optional packages are missing."""
    if name == "fixture":
        from policyear.backends.fixture import FixtureSTT, FixtureTTS

        return FixtureTTS(), FixtureSTT()
    if name == "sandbox":
        from policyear.backends.sandbox import EspeakTTS, PocketSphinxSTT

        return EspeakTTS(), PocketSphinxSTT()
    if name == "reference":
        from policyear.backends.reference import FasterWhisperSTT, KokoroTTS

        return KokoroTTS(), FasterWhisperSTT(stt_model or "base.en")
    if name == "external":
        from policyear.backends.external import NoRender, load_external

        return NoRender(), load_external(stt_model)
    raise ValueError(f"unknown backend {name!r}; known: {', '.join(BACKENDS)}")


def require_16k(sample_rate: int) -> None:
    """The STT protocol's one check: the declared rate must be 16 kHz (the samples themselves are trusted)."""
    if sample_rate != 16000:
        raise ValueError(f"STT backends take 16 kHz audio; got a declared rate of {sample_rate} Hz")


def worker_threads(workers: int) -> int:
    """Threads per worker process: POLICYEAR_CPU_THREADS when set, else max(1, cores // workers), so `workers`
    processes do not each start one thread per core."""
    explicit = int(os.environ.get(CPU_THREADS, "0") or 0)
    return explicit if explicit > 0 else max(1, (os.cpu_count() or 1) // max(1, workers))


def cap_threads(threads: int) -> None:
    """Worker-process initializer: every engine in this process uses at most `threads` threads. Runs before the
    engine loads (the engines read these when they start; torch is told directly if it is already imported)."""
    for name in (CPU_THREADS, *_THREAD_VARS):
        os.environ[name] = str(threads)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(threads)


def worker_pool(workers: int, threads: int, max_tasks_per_child: int | None = None) -> ProcessPoolExecutor:
    """Worker processes for renders or decodes: started fresh (spawn), never forked, because a fork of a process
    whose torch or CTranslate2 thread pool has started can hang (a 16-clip Kokoro render at 2 forked workers sat at
    0% CPU after the parent had rendered in-process; Dec 25), and each capped at `threads` threads."""
    return ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn"),
                               max_tasks_per_child=max_tasks_per_child, initializer=cap_threads, initargs=(threads,))


def package_version(distribution: str) -> str:
    """The installed version of a distribution, or 'absent'."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "absent"
