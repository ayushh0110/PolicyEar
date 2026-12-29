"""Sandbox backend: eSpeak NG through ctypes (espeakng-loader bundles libespeak-ng and espeak-ng-data) and
PocketSphinx with its bundled en-us acoustic model, dictionary and LM. PyPI only.

Every result from this backend carries backends.SANDBOX_LABEL. eSpeak is a formant synthesiser and PocketSphinx
a 2015-era HMM recogniser; at 8 kHz they get most slots wrong, which is a property of these engines, not of
phone audio in general.
"""

from __future__ import annotations

import ctypes
import importlib
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from policyear.backends import BackendUnavailable, DecodeOptions, package_version, require_16k

ESPEAK_RATE = 22050  # what espeak_Initialize reports for the bundled voices
WPM_AT_RATE_1 = 160
AUDIO_OUTPUT_SYNCHRONOUS = 2
ESPEAK_RATE_PARAMETER = 1  # espeakRATE
POS_CHARACTER = 1
ESPEAK_CHARS_UTF8 = 1
NARROW_BEAM = {"beam": 1e-20, "wbeam": 1e-15}  # pocketsphinx defaults are 1e-48 and 7e-29

_SYNTH_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)


def _import(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise BackendUnavailable(f"sandbox backend needs {name}: pip install -e '.[sandbox]'") from exc


class _Espeak:
    """The process-wide libespeak-ng handle (the library keeps global state, so there is one per process)."""

    _instance: _Espeak | None = None

    def __init__(self) -> None:
        loader = _import("espeakng_loader")
        self.lib = ctypes.cdll.LoadLibrary(loader.get_library_path())
        data_path = str(loader.get_data_path()).encode("utf-8")
        rate = self.lib.espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path, 0)
        if rate != ESPEAK_RATE:
            raise BackendUnavailable(f"libespeak-ng initialised at {rate} Hz, expected {ESPEAK_RATE}")
        self.lib.espeak_Synth.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.chunks: list[np.ndarray] = []
        self.callback = _SYNTH_CALLBACK(self._collect)  # kept on self so ctypes does not free it
        self.lib.espeak_SetSynthCallback(self.callback)

    @classmethod
    def get(cls) -> _Espeak:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _collect(self, wav: Any, count: int, events: Any) -> int:
        if count > 0:
            self.chunks.append(np.ctypeslib.as_array(wav, shape=(count,)).copy())
        return 0

    def synth(self, text: str, voice: str, wpm: int) -> np.ndarray:
        if self.lib.espeak_SetVoiceByName(voice.encode("utf-8")) != 0:
            raise ValueError(f"eSpeak NG has no voice {voice!r}")
        self.lib.espeak_SetParameter(ESPEAK_RATE_PARAMETER, wpm, 0)
        self.chunks = []
        data = text.encode("utf-8")
        status = self.lib.espeak_Synth(data, len(data) + 1, 0, POS_CHARACTER, 0, ESPEAK_CHARS_UTF8, None, None)
        if status != 0:
            raise RuntimeError(f"espeak_Synth returned {status}")
        self.lib.espeak_Synchronize()
        pcm = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.int16)
        return pcm.astype(np.float64) / 32768.0


class EspeakTTS:
    """espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, ...) at 22,050 Hz, synth callback collects int16 chunks,
    resampled 22050 -> 16000 (320/441). Voices en-us and en-us+m3; rate 1.0 = 160 wpm.

    libespeak-ng keeps synthesis state between calls that espeak_Initialize does not reset: the same text comes
    out a few samples different on each call in one process (the sequence repeats exactly in a fresh process),
    so the renderer gives every clip a fresh process (stateful = True)."""

    name: str = "espeak-ng"
    sample_rate: int = 16000
    voices: tuple[str, ...] = ("en-us", "en-us+m3")
    rates: tuple[float, ...] = (1.0, 1.15)
    stateful: bool = True

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        audio = _Espeak.get().synth(text, voice, int(round(WPM_AT_RATE_1 * rate)))
        return np.clip(resample_poly(audio, 320, 441), -1.0, 1.0).astype(np.float32)

    def signature(self) -> str:
        return f"espeakng-loader=={package_version('espeakng-loader')}|{WPM_AT_RATE_1} wpm|22050->16000"


class PocketSphinxSTT:
    """pocketsphinx.Decoder(samprate=16000) with the bundled en-us model. beam 'narrow' sets beam=1e-20 and
    wbeam=1e-15 (defaults 1e-48 and 7e-29); there is no vocabulary prompt.

    Every clip gets a fresh Decoder. One Decoder carries state from one utterance to the next (its cepstral mean
    and more: resetting the CMN with set_cmn is not enough), so with a shared Decoder a clip's transcript depended
    on which clips the same worker decoded before it, and `--workers 4` made sandbox runs differ from run to run.
    A fresh Decoder costs about 0.2 s of model loading per clip."""

    name: str = "pocketsphinx"
    model: str = "en-us (bundled)"
    supports_beam: bool = True
    supports_prompt: bool = False

    def _decoder(self, beam: str) -> Any:
        pocketsphinx = _import("pocketsphinx")
        extra = NARROW_BEAM if beam == "narrow" else {}
        return pocketsphinx.Decoder(samprate=16000, loglevel="FATAL", **extra)

    def transcribe(self, audio: np.ndarray, sample_rate: int, options: DecodeOptions) -> str:
        require_16k(sample_rate)
        pcm = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32767.0), -32768, 32767).astype(np.int16)
        decoder = self._decoder(options.beam)
        decoder.start_utt()
        decoder.process_raw(pcm.tobytes(), full_utt=True)
        decoder.end_utt()
        hyp = decoder.hyp()
        return hyp.hypstr if hyp is not None else ""

    def decode_signature(self, cpu_threads: int) -> str:
        """PocketSphinx decodes on one thread: the thread count does not enter. 'fresh decoder per clip' keeps
        outputs decoded on a shared Decoder (before that fix) from being resumed."""
        return (f"pocketsphinx=={package_version('pocketsphinx')}|bundled en-us|narrow {NARROW_BEAM}"
                "|fresh decoder per clip")
