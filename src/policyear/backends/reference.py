"""Reference backend: Kokoro-82M (hexgrad/Kokoro-82M, voices af_heart and am_michael, 24 kHz resampled to 16 kHz)
and faster-whisper tiny.en / base.en / small.en (CTranslate2, CPU int8, temperature 0 with no fallback,
condition_on_previous_text False, vad_filter False, without_timestamps True, beam_size 5 or 1, initial_prompt =
vocabulary prompt).

Imports are lazy, so `get_backends("reference")` is cheap and a worker process loads its own engine. Nothing is
downloaded unless POLICYEAR_ALLOW_DOWNLOAD=1. huggingface_hub reads HF_HUB_OFFLINE once, when it is first
imported, and Kokoro's hf_hub_download takes no local_files_only, so importing this module sets HF_HUB_OFFLINE=1
and TRANSFORMERS_OFFLINE=1 before anything can import huggingface_hub, kokoro or transformers, and every engine
load checks that huggingface_hub really is offline (it refuses when something imported it earlier). A missing
package, weight file or spaCy model raises BackendUnavailable naming it and the command that fetches it
(`python -m policyear.measure --fetch`, or `make fetch-reference`). `fetch()` is that command: it installs spaCy's
en_core_web_sm 3.7.1 from its Hugging Face wheel (SPACY_WHEEL, with --no-deps: the wheel asks for spaCy < 3.8 and
works on the 3.8 that misaki installs), then loads every engine once with downloads allowed. misaki would otherwise
run `spacy download` itself, which needs pip and GitHub and ended in a raw traceback on the first measurement.

misaki[en] also pulls in spacy-curated-transformers, which Kokoro does not use and which fails to import on torch
2.16 (it calls torch.jit.script); when it is installed and broken, every engine load refuses with the uninstall
command.

Kokoro's English G2P speaks a word outside its lexicon through eSpeak; when eSpeak cannot start, kokoro 0.9.4 only
logs a warning and leaves such words out of the audio. Every carrier name here is invented, so the engine refuses
to load unless that fallback is on and gives phonemes for every word of every carrier name.

Kokoro's vocoder draws random noise (its sine excitation), so each render seeds torch from its own text, voice and
rate: the same arguments give the same clip in any process on one machine. Across machines and torch versions the
audio can still differ in the last bits, which is why the transcripts, not the audio, are what gets scored.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from policyear.backends import (
    CPU_THREADS,
    REFERENCE_STT_MODELS,
    WHISPER_BEAM_SIZE,
    BackendUnavailable,
    DecodeOptions,
    package_version,
    require_16k,
)
from policyear.catalogue import load_catalogue

STT_MODELS = REFERENCE_STT_MODELS
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_FILES = ("config.json", "kokoro-v1_0.pth")
KOKORO_RATE = 24000
KOKORO_LANG = "a"  # American English G2P (misaki)
SPACY_MODEL = "en_core_web_sm"  # misaki's English G2P loads it, and downloads it when it is missing
SPACY_MODEL_VERSION = "3.7.1"
# spaCy's own wheel on Hugging Face (spacy/en_core_web_sm), pinned to the commit that holds 3.7.1 and to its sha256
# (pip checks the #sha256 fragment), so --fetch installs the version the first measurement (measure/day1) ran with.
SPACY_WHEEL = (
    "https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f8155286360bf5486fe399e2738d1df7ded2/"
    "en_core_web_sm-any-py3-none-any.whl#sha256=86cc141f63942d4b2c5fcee06630fd6f904788d2f0ab005cce45aadb8fb73889"
)
CURATED = "spacy_curated_transformers"  # pulled in by misaki[en]; not used by Kokoro's G2P
CURATED_UNINSTALL = "python -m pip uninstall -y spacy-curated-transformers curated-transformers curated-tokenizers"
WHISPER_REPOS = {model: f"Systran/faster-whisper-{model}" for model in STT_MODELS}
WHISPER_FILES = ("config.json", "model.bin")
ALLOW_DOWNLOAD = "POLICYEAR_ALLOW_DOWNLOAD"
FETCH_HINT = (
    "run `python -m policyear.measure --fetch` (or `make fetch-reference`) once with network, using the "
    ".venv-reference interpreter; see MEASURE.md"
)
INSTALL_HINT = (
    "create .venv-reference with Python 3.10 to 3.12 and install .[reference,dev] into it (`make venv-reference`, "
    "or the Windows PowerShell steps in MEASURE.md); kokoro has no wheel for 3.13"
)
ESPEAK_FIX = (
    "reinstall the eSpeak pieces misaki uses with the .venv-reference interpreter: "
    "`python -m pip install --force-reinstall espeakng-loader phonemizer-fork`"
)
OFFLINE_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def downloads_allowed() -> bool:
    return os.environ.get(ALLOW_DOWNLOAD) == "1"


def _offline_unless_allowed() -> None:
    """Hugging Face reads HF_HUB_OFFLINE when it is first imported, so this runs at this module's import, before
    any engine import (and again before each load, which costs nothing)."""
    if not downloads_allowed():
        for name in OFFLINE_VARS:
            os.environ[name] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


_offline_unless_allowed()


def _import(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise BackendUnavailable(f"reference backend cannot import {module} ({exc}); {INSTALL_HINT}") from exc


def _hub() -> Any:
    """huggingface_hub, after checking that its offline mode (fixed when it was first imported) is what
    POLICYEAR_ALLOW_DOWNLOAD asks for."""
    _offline_unless_allowed()
    hub = _import("huggingface_hub")
    offline = bool(_import("huggingface_hub.constants").HF_HUB_OFFLINE)
    if not offline and not downloads_allowed():
        raise BackendUnavailable("huggingface_hub was imported before PolicyEar could set HF_HUB_OFFLINE, so it "
                                 "would download; run `python -m policyear.measure` in a fresh process")
    if offline and downloads_allowed():
        raise BackendUnavailable(f"huggingface_hub is offline ({' or '.join(OFFLINE_VARS)} is set in your "
                                 "environment), so it cannot fetch; unset it and run the fetch again")
    return hub


def _cached_file(repo_id: str, filename: str) -> str | None:
    """Path of a file in the local Hugging Face cache, or None when it is not there."""
    found = _hub().try_to_load_from_cache(repo_id, filename)
    return found if isinstance(found, str) else None


def _require_cached(repo_id: str, filenames: Sequence[str]) -> None:
    if downloads_allowed():
        return
    missing = [name for name in filenames if _cached_file(repo_id, name) is None]
    if missing:
        raise BackendUnavailable(
            f"{repo_id} weights are not in the local Hugging Face cache ({', '.join(missing)} missing); {FETCH_HINT}"
        )


def spacy_install_command(python: str = "python") -> str:
    return f"{python} -m pip install --no-deps {SPACY_WHEEL}"


def _spacy_model_missing() -> str:
    return (f"spaCy model {SPACY_MODEL} (used by Kokoro's English G2P) is not installed; {FETCH_HINT}, or install "
            f"it yourself: `{spacy_install_command()}`")


def _require_spacy_model() -> None:
    """Refuse before misaki tries `spacy download` itself, whether or not downloads are allowed."""
    if importlib.util.find_spec(SPACY_MODEL) is None:
        raise BackendUnavailable(_spacy_model_missing())


def _curated_problem() -> str | None:
    """Why spacy-curated-transformers, when installed, cannot be imported (spaCy then fails inside misaki)."""
    if importlib.util.find_spec(CURATED) is None:
        return None
    try:
        importlib.import_module(CURATED)
    except (AttributeError, ImportError) as exc:  # torch 2.16 has no torch.jit.script: AttributeError
        return (f"spacy-curated-transformers is installed and fails to import ({type(exc).__name__}: {exc}); "
                f"Kokoro does not use it, so uninstall it with the .venv-reference interpreter: `{CURATED_UNINSTALL}`")
    return None


def _require_curated_ok() -> None:
    problem = _curated_problem()
    if problem:
        raise BackendUnavailable(problem)


def install_spacy_model(python: str = sys.executable) -> str:
    """Install en_core_web_sm from SPACY_WHEEL with this interpreter's pip unless it is already there; one line
    saying what happened. Refuses with the command to run when this venv has no pip (a venv made by uv) or pip
    fails."""
    if importlib.util.find_spec(SPACY_MODEL) is not None:
        return f"spaCy {SPACY_MODEL}: already installed"
    if importlib.util.find_spec("pip") is None:
        raise BackendUnavailable(
            f"spaCy model {SPACY_MODEL} is not installed and this venv has no pip; run "
            f"`uv pip install --python {python} --no-deps {SPACY_WHEEL}`, or `{python} -m ensurepip` and --fetch again"
        )
    proc = subprocess.run([python, "-m", "pip", "install", "--no-deps", SPACY_WHEEL], capture_output=True, text=True)
    importlib.invalidate_caches()
    if proc.returncode != 0 or importlib.util.find_spec(SPACY_MODEL) is None:
        last = (proc.stderr.strip().splitlines() or ["no output"])[-1]
        raise BackendUnavailable(f"pip could not install {SPACY_MODEL} ({last}); run `{spacy_install_command(python)}`")
    return f"spaCy {SPACY_MODEL} {SPACY_MODEL_VERSION}: installed from Hugging Face"


def missing_requirements(models: Sequence[str] = STT_MODELS) -> list[str]:
    """Everything `make measure` needs that is not here, one line each, without loading any engine; [] when
    nothing is missing."""
    problems = [f"package {name} is not installed ({INSTALL_HINT})"
                for name in ("torch", "kokoro", "faster_whisper", "huggingface_hub")
                if importlib.util.find_spec(name) is None]
    if problems:
        return problems
    checks: list[tuple[str, Sequence[str]]] = [
        (KOKORO_REPO, (*KOKORO_FILES, *(f"voices/{v}.pt" for v in KokoroTTS.voices)))
    ]
    checks += [(WHISPER_REPOS[m], WHISPER_FILES) for m in models]
    for repo_id, filenames in checks:
        missing = [name for name in filenames if _cached_file(repo_id, name) is None]
        if missing:
            problems.append(f"{repo_id}: {', '.join(missing)} not in the Hugging Face cache ({FETCH_HINT})")
    if importlib.util.find_spec(SPACY_MODEL) is None:
        problems.append(_spacy_model_missing())
    curated = _curated_problem()
    if curated:
        problems.append(curated)
    return problems


def weights_revision(repo_id: str, filename: str) -> str:
    """The Hugging Face snapshot (commit) the cached file comes from, or 'not cached'."""
    found = _cached_file(repo_id, filename)
    if found is None:
        return "not cached"
    parts = Path(found).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts[:-1] else f"file {found}"


# What fixes faster-whisper's output besides the samples and DecodeOptions (FasterWhisperSTT.transcribe's fixed
# arguments and the engine's construction); part of every resume key.
WHISPER_DECODE = "int8|language en|temperature 0|condition_on_previous_text off|vad_filter off|without_timestamps"


def _render_seed(text: str, voice: str, rate: float) -> int:
    digest = hashlib.sha256(f"{voice}|{rate:.3f}|{text}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _espeak_cause() -> str:
    """Why misaki's EspeakFallback does not start (KPipeline logs this and goes on without it)."""
    try:
        importlib.import_module("misaki.espeak").EspeakFallback(british=False)
    except Exception as exc:  # whatever KPipeline caught; it is only reported
        first = str(exc).strip().splitlines()
        return f"{type(exc).__name__}: {first[0]}" if first else type(exc).__name__
    return "it started when tried again, so the cause is intermittent"


def _require_g2p_covers(pipeline: Any, names: Sequence[str]) -> None:
    """Refuse a Kokoro pipeline that would leave a word of any of these names out of the audio."""
    g2p = getattr(pipeline, "g2p", None)
    if g2p is None or not hasattr(g2p, "fallback"):
        raise BackendUnavailable("kokoro's KPipeline has no g2p.fallback to check (a kokoro other than 0.9.x?); "
                                 "install kokoro 0.9.4 into .venv-reference")
    if g2p.fallback is None:
        raise BackendUnavailable(f"Kokoro's eSpeak fallback is off ({_espeak_cause()}), so it would leave words "
                                 f"outside its lexicon, every invented carrier name among them, out of the audio; "
                                 f"{ESPEAK_FIX}")
    for name in names:
        _, tokens = g2p(name)
        dropped = [tk.text for tk in tokens if any(c.isalpha() for c in tk.text) and not tk.phonemes]
        if dropped:
            raise BackendUnavailable(f"Kokoro's G2P gives no phonemes for {', '.join(dropped)} in {name!r}, so "
                                     f"they would be left out of the audio; {ESPEAK_FIX}")


def _to_numpy(audio: Any) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class KokoroTTS:
    """kokoro.KPipeline(lang_code='a', device='cpu'), speed = rate, one segment per call; 24 kHz output resampled
    to 16 kHz by resample_poly(2, 3)."""

    name: str = "kokoro-82m"
    sample_rate: int = 16000
    voices: tuple[str, ...] = ("af_heart", "am_michael")
    rates: tuple[float, ...] = (1.0, 1.15)
    stateful: bool = False

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._torch: Any = None

    def load(self) -> Any:
        if self._pipeline is None:
            _hub()  # before kokoro, which imports huggingface_hub and transformers
            self._torch = _import("torch")
            threads = int(os.environ.get(CPU_THREADS, "0") or 0)  # set per worker by backends.cap_threads
            if threads > 0:
                self._torch.set_num_threads(threads)
            kokoro = _import("kokoro")
            _require_cached(KOKORO_REPO, (*KOKORO_FILES, *(f"voices/{v}.pt" for v in self.voices)))
            _require_spacy_model()
            _require_curated_ok()
            kwargs: dict[str, Any] = {"lang_code": KOKORO_LANG, "device": "cpu"}
            if "repo_id" in inspect.signature(kokoro.KPipeline).parameters:  # kokoro >= 0.9 takes it, 0.7 does not
                kwargs["repo_id"] = KOKORO_REPO
            pipeline = kokoro.KPipeline(**kwargs)
            _require_g2p_covers(pipeline, load_catalogue().carrier_names())
            self._pipeline = pipeline
        return self._pipeline

    def render(self, text: str, voice: str, rate: float) -> np.ndarray:
        if voice not in self.voices:
            raise ValueError(f"Kokoro voice must be one of {', '.join(self.voices)}, got {voice!r}")
        pipeline = self.load()
        self._torch.manual_seed(_render_seed(text, voice, rate))
        chunks = [_to_numpy(result.audio) for result in pipeline(text, voice=voice, speed=rate, split_pattern=None)
                  if result.audio is not None]
        if not chunks:
            raise RuntimeError(f"Kokoro returned no audio for {text!r}")
        audio = resample_poly(np.concatenate(chunks).astype(np.float64), 2, 3)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    def signature(self) -> str:
        versions = "|".join(f"{d}=={package_version(d)}" for d in ("kokoro", "misaki", "torch", "spacy"))
        return (f"{versions}|{KOKORO_REPO}@{weights_revision(KOKORO_REPO, KOKORO_FILES[1])}|lang {KOKORO_LANG}|"
                f"seed sha256(voice|rate|text)|24000->16000")


class FasterWhisperSTT:
    """faster_whisper.WhisperModel(model, device='cpu', compute_type='int8'); decoding as the module docstring
    says. The engine loads on first use (or load()), so creating the backend costs nothing."""

    name: str = "faster-whisper"
    supports_beam: bool = True
    supports_prompt: bool = True

    def __init__(self, model: str = "base.en", cpu_threads: int | None = None):
        if model not in STT_MODELS:
            raise ValueError(f"unknown faster-whisper model {model!r}; known: {', '.join(STT_MODELS)}")
        self.model = model
        self.cpu_threads = int(os.environ.get(CPU_THREADS, "0")) if cpu_threads is None else cpu_threads
        self._engine: Any = None

    def load(self) -> Any:
        if self._engine is None:
            _hub()
            faster_whisper = _import("faster_whisper")
            _require_cached(WHISPER_REPOS[self.model], WHISPER_FILES)
            try:
                self._engine = faster_whisper.WhisperModel(
                    self.model, device="cpu", compute_type="int8", cpu_threads=self.cpu_threads,
                    local_files_only=not downloads_allowed(),
                )
            except FileNotFoundError as exc:  # huggingface_hub's LocalEntryNotFoundError is one
                raise BackendUnavailable(f"faster-whisper {self.model} weights could not be loaded offline ({exc}); "
                                         f"{FETCH_HINT}") from exc
        return self._engine

    def transcribe(self, audio: np.ndarray, sample_rate: int, options: DecodeOptions) -> str:
        require_16k(sample_rate)
        segments, _ = self.load().transcribe(
            np.asarray(audio, dtype=np.float32),
            language="en",
            beam_size=WHISPER_BEAM_SIZE[options.beam],
            temperature=0.0,  # one temperature: no fallback to sampling
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
            initial_prompt=options.prompt,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def decode_signature(self, cpu_threads: int) -> str:
        versions = "|".join(f"{d}=={package_version(d)}" for d in ("faster-whisper", "ctranslate2"))
        repo = WHISPER_REPOS[self.model]
        return f"{versions}|{repo}@{weights_revision(repo, 'model.bin')}|{WHISPER_DECODE}|cpu_threads {cpu_threads}"


def fetch(models: Sequence[str] = STT_MODELS) -> list[str]:
    """Download every weight file and the spaCy model by loading each engine once (needs network and
    POLICYEAR_ALLOW_DOWNLOAD=1). Returns one line per engine loaded."""
    if not downloads_allowed():
        raise BackendUnavailable(f"fetch needs {ALLOW_DOWNLOAD}=1 (`python -m policyear.measure --fetch` sets it)")
    done = [install_spacy_model()]
    tts = KokoroTTS()
    for voice in tts.voices:
        audio = tts.render("my zip code is zero two one three nine", voice, 1.0)
        done.append(f"Kokoro-82M {voice}: {len(audio) / tts.sample_rate:.1f} s of audio")
    for model in models:
        text = FasterWhisperSTT(model).transcribe(audio, 16000, DecodeOptions())
        done.append(f"faster-whisper {model}: {text!r}")
    return done
