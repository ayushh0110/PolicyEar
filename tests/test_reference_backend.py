"""The reference backend's own logic, with the engines replaced by fakes (the weights cannot be fetched here).

What is checked: the pinned decoding options, offline by default (HF_HUB_OFFLINE set before huggingface_hub
is first imported, checked in a fresh interpreter), a clear BackendUnavailable for a missing package, weight file
or spaCy model, Kokoro refusing to run when its G2P would drop invented carrier names, Kokoro's 24 -> 16 kHz output
and its per-render seed, and that `python -m policyear.measure` writes scoreable runs, a timing file and a zip
without audio (on the fixture backend, which runs the same steps)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import textwrap
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from policyear.backends import BackendUnavailable, DecodeOptions
from policyear.backends import reference as ref
from policyear.measure import budget_hours, main, pack, run_full, run_measure
from policyear.score import score_run

SRC = Path(__file__).resolve().parents[1] / "src"


class _FakeWhisperModel:
    instances: list[_FakeWhisperModel] = []

    def __init__(self, model: str, **kwargs: Any):
        self.model, self.kwargs = model, kwargs
        self.calls: list[tuple[np.ndarray, dict[str, Any]]] = []
        _FakeWhisperModel.instances.append(self)

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, None]:
        self.calls.append((audio, kwargs))
        segments = (types.SimpleNamespace(text=t) for t in (" my zip is", " 02139. "))
        return segments, None


class _FakeG2P:
    """Misaki.en.G2P as KPipeline holds it: .fallback (None when eSpeak did not start) and a call that returns
    (phonemes, tokens); a token kokoro could not phonemise has phonemes None, and unk='' drops it from the audio."""

    def __init__(self, fallback: object | None, drops: frozenset[str]):
        self.fallback, self.drops = fallback, drops

    def __call__(self, text: str) -> tuple[str, list[Any]]:
        tokens = [types.SimpleNamespace(text=w, phonemes=None if w in self.drops else "x") for w in text.split()]
        tokens.append(types.SimpleNamespace(text=".", phonemes=""))  # punctuation has no phonemes and is fine
        return "", tokens


class _FakePipeline:
    fallback: object | None = object()
    drops: frozenset[str] = frozenset()

    def __init__(self, lang_code: str, repo_id: str | None = None, device: str | None = None):
        self.args = {"lang_code": lang_code, "repo_id": repo_id, "device": device}
        self.g2p = _FakeG2P(_FakePipeline.fallback, _FakePipeline.drops)

    def __call__(self, text: str, voice: str, speed: float, split_pattern: str | None) -> Any:
        for value in (0.5, 2.0):  # two chunks of 0.1 s at 24 kHz; the second one is too loud and gets clipped
            yield types.SimpleNamespace(audio=np.full(2400, value, dtype=np.float32))
        yield types.SimpleNamespace(audio=None)  # a chunk with no phonemes


class _HubConstants:
    """Huggingface_hub.constants; the real one fixes HF_HUB_OFFLINE at import, this one reads it on every access
    unless a test pins it."""

    pinned: bool | None = None

    @property
    def HF_HUB_OFFLINE(self) -> bool:  # noqa: N802 (the real constant's name)
        return os.environ.get("HF_HUB_OFFLINE") == "1" if self.pinned is None else self.pinned


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake faster_whisper, kokoro, torch and huggingface_hub modules, every weight file cached, downloads not
    allowed."""
    seeds: list[int] = []
    constants = _HubConstants()
    fakes = {
        "faster_whisper": types.SimpleNamespace(WhisperModel=_FakeWhisperModel),
        "kokoro": types.SimpleNamespace(KPipeline=_FakePipeline),
        "torch": types.SimpleNamespace(manual_seed=seeds.append),
        "huggingface_hub": types.SimpleNamespace(),
        "huggingface_hub.constants": constants,
    }
    _FakeWhisperModel.instances.clear()
    monkeypatch.delenv(ref.ALLOW_DOWNLOAD, raising=False)
    for name in ref.OFFLINE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ref, "_import", lambda name: fakes[name])
    monkeypatch.setattr(ref, "_cached_file", lambda repo, name: f"/cache/{repo}/{name}")
    monkeypatch.setattr(ref, "_require_spacy_model", lambda: None)
    return {"seeds": seeds, "constants": constants}


def test_whisper_decodes_with_the_pinned_options_and_offline(engines: dict[str, Any]):
    stt = ref.FasterWhisperSTT("base.en")
    audio = np.zeros(16000, dtype=np.float32)
    assert stt.transcribe(audio, 16000, DecodeOptions(prompt="Quillon Mutual")) == "my zip is 02139."
    stt.transcribe(audio, 16000, DecodeOptions(beam="narrow"))
    (engine,) = _FakeWhisperModel.instances  # loaded once, reused
    assert engine.model == "base.en"
    assert engine.kwargs == {"device": "cpu", "compute_type": "int8", "cpu_threads": 0, "local_files_only": True}
    first, second = engine.calls[0][1], engine.calls[1][1]
    assert first == {"language": "en", "beam_size": 5, "temperature": 0.0, "condition_on_previous_text": False,
                     "vad_filter": False, "without_timestamps": True, "initial_prompt": "Quillon Mutual"}
    assert second["beam_size"] == 1 and second["initial_prompt"] is None
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_the_decode_signature_names_versions_weights_settings_and_threads(engines: dict[str, Any],
                                                                         monkeypatch: pytest.MonkeyPatch):
    """A resume key covers every engine setting, so outputs from another engine version,
    weights revision or thread count are decoded again rather than reused."""
    monkeypatch.setattr(ref, "_cached_file",
                        lambda repo, name: f"/cache/models--x/snapshots/abc123/{name}")
    stt = ref.FasterWhisperSTT("base.en")
    one, two = stt.decode_signature(1), stt.decode_signature(2)
    assert one != two and "cpu_threads 2" in two
    assert "faster-whisper==" in one and "ctranslate2==" in one and "Systran/faster-whisper-base.en@abc123" in one
    assert "temperature 0" in one and "without_timestamps" in one
    assert ref.FasterWhisperSTT("small.en").decode_signature(1) != one
    tts = ref.KokoroTTS().signature()
    assert "kokoro==" in tts and "torch==" in tts and "hexgrad/Kokoro-82M@abc123" in tts


def test_kokoro_takes_its_thread_cap_from_the_environment(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    threads: list[int] = []
    torch = types.SimpleNamespace(manual_seed=engines["seeds"].append, set_num_threads=threads.append)
    original = ref._import
    monkeypatch.setattr(ref, "_import", lambda name: torch if name == "torch" else original(name))
    monkeypatch.setenv(ref.CPU_THREADS, "2")
    monkeypatch.setattr(ref, "_require_g2p_covers", lambda pipeline, names: None)
    ref.KokoroTTS().load()
    assert threads == [2]


def test_a_huggingface_hub_imported_online_is_refused(engines: dict[str, Any]):
    """Something imported huggingface_hub before PolicyEar set HF_HUB_OFFLINE: its constant stays False, and the
    engines would download, so loading refuses."""
    engines["constants"].pinned = False
    with pytest.raises(BackendUnavailable, match="fresh process"):
        ref.FasterWhisperSTT("base.en").load()
    with pytest.raises(BackendUnavailable, match="fresh process"):
        ref.KokoroTTS().load()


def test_a_fetch_with_the_hub_offline_says_so(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ref.ALLOW_DOWNLOAD, "1")
    engines["constants"].pinned = True
    with pytest.raises(BackendUnavailable, match="HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set"):
        ref.FasterWhisperSTT("base.en").load()


_STUB_HUB = """
import json, os
from pathlib import Path
from . import constants
Path(os.environ["STUB_HUB_RECORD"]).write_text(json.dumps({{k: os.environ.get(k) for k in {names!r}}}))
def try_to_load_from_cache(repo_id, filename):
    return None
"""
_STUB_CONSTANTS = """
import os
HF_HUB_OFFLINE = any(os.environ.get(k, "").upper() in {{"1", "ON", "YES", "TRUE"}} for k in {names!r})
"""


@pytest.mark.parametrize(("mode", "offline"), [(["--run"], "1"), (["--fetch"], None)], ids=["run", "fetch"])
def test_offline_is_set_before_huggingface_hub_is_first_imported(tmp_path: Path, mode: list[str], offline: str | None):
    """A fresh interpreter, so the real import order is what gets tested: a stub huggingface_hub records the
    environment at the moment it is imported. --run must see both offline variables set; --fetch (which allows
    downloads in its own process) must see neither. The stub torch and kokoro only need to be findable; kokoro
    refuses to import, so the fetch stops at a clear message right after huggingface_hub."""
    stubs = tmp_path / "stubs"
    for name in ("huggingface_hub", "torch", "kokoro", "faster_whisper"):
        (stubs / name).mkdir(parents=True)
        (stubs / name / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "huggingface_hub" / "__init__.py").write_text(
        textwrap.dedent(_STUB_HUB.format(names=ref.OFFLINE_VARS)), encoding="utf-8")
    (stubs / "huggingface_hub" / "constants.py").write_text(
        textwrap.dedent(_STUB_CONSTANTS.format(names=ref.OFFLINE_VARS)), encoding="utf-8")
    (stubs / "kokoro" / "__init__.py").write_text("raise ImportError('stub kokoro')\n", encoding="utf-8")
    record = tmp_path / "hub-import-env.json"
    env = {k: v for k, v in os.environ.items() if k not in (*ref.OFFLINE_VARS, ref.ALLOW_DOWNLOAD)}
    env.update(PYTHONPATH=os.pathsep.join([str(stubs), str(SRC)]), STUB_HUB_RECORD=str(record))
    proc = subprocess.run([sys.executable, "-m", "policyear.measure", *mode, "--out", str(tmp_path / "m")],
                          capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr, proc.stderr
    assert json.loads(record.read_text(encoding="utf-8")) == dict.fromkeys(ref.OFFLINE_VARS, offline)


def test_whisper_trusts_only_a_declared_16k(engines: dict[str, Any]):
    with pytest.raises(ValueError):
        ref.FasterWhisperSTT("tiny.en").transcribe(np.zeros(8000, dtype=np.float32), 8000, DecodeOptions())
    with pytest.raises(ValueError):
        ref.FasterWhisperSTT("large-v3")


def test_downloads_only_when_allowed(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ref.ALLOW_DOWNLOAD, "1")
    monkeypatch.setattr(ref, "_cached_file", lambda repo, name: None)  # nothing cached, but fetching is allowed
    ref.FasterWhisperSTT("small.en").load()
    assert _FakeWhisperModel.instances[-1].kwargs["local_files_only"] is False


def test_missing_weights_name_the_repo_and_the_fetch_command(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ref, "_cached_file", lambda repo, name: None if name == "model.bin" else "/cache/x")
    with pytest.raises(BackendUnavailable, match=r"Systran/faster-whisper-base\.en .*model\.bin.*make fetch-reference"):
        ref.FasterWhisperSTT("base.en").load()
    monkeypatch.setattr(ref, "_cached_file", lambda repo, name: None if name.startswith("voices/") else "/cache/x")
    with pytest.raises(BackendUnavailable, match=r"voices/af_heart\.pt"):
        ref.KokoroTTS().render("hello", "af_heart", 1.0)


def test_a_missing_package_is_a_clear_refusal(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ref, "_hub", lambda: None)
    monkeypatch.setattr(ref.importlib, "import_module", _no_module)
    with pytest.raises(BackendUnavailable, match="faster_whisper.*make venv-reference"):
        ref.FasterWhisperSTT("base.en").load()


def _no_module(name: str) -> Any:
    raise ModuleNotFoundError(f"No module named {name!r}")


def test_kokoro_refuses_when_its_espeak_fallback_is_off(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    """Kokoro 0.9.4 KPipeline: when misaki's EspeakFallback raises, it logs a warning and builds
    G2P(fallback=None, unk=''), which leaves every word outside its lexicon (all the invented carriers) out of the
    audio. Loading refuses, with the cause from building EspeakFallback again and the fix."""
    monkeypatch.setattr(_FakePipeline, "fallback", None)

    def no_espeak(british: bool) -> None:
        raise RuntimeError("espeak not installed on your system\nsecond line")

    monkeypatch.setitem(sys.modules, "misaki.espeak", types.SimpleNamespace(EspeakFallback=no_espeak))
    with pytest.raises(BackendUnavailable) as caught:
        ref.KokoroTTS().render("hello", "af_heart", 1.0)
    message = str(caught.value)
    assert "eSpeak fallback is off (RuntimeError: espeak not installed on your system)" in message
    assert "carrier" in message and "--force-reinstall espeakng-loader phonemizer-fork" in message
    assert "\n" not in message


def test_kokoro_refuses_when_its_g2p_drops_a_carrier_word(engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_FakePipeline, "drops", frozenset({"Harrowgate"}))
    with pytest.raises(BackendUnavailable, match=r"no phonemes for Harrowgate in 'Harrowgate Mutual'"):
        ref.KokoroTTS().load()


def test_the_installed_kokoro_still_falls_back_silently_as_described():
    """The check above relies on kokoro 0.9.x building G2P(fallback=None, unk='') when eSpeak fails; this reads
    the installed source, where there is one."""
    spec = importlib.util.find_spec("kokoro")  # finds the package without importing it (or torch)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("kokoro not installed")
    source = (Path(spec.submodule_search_locations[0]) / "pipeline.py").read_text(encoding="utf-8")
    assert "fallback = None" in source and "fallback=fallback, unk=''" in source


def test_kokoro_renders_16k_float32_clipped_and_seeds_each_render(engines: dict[str, Any]):
    tts = ref.KokoroTTS()
    audio = tts.render("zip code zero two one three nine", "am_michael", 1.15)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == 3200, "4,800 samples at 24 kHz are 3,200 at 16 kHz"
    assert np.abs(audio).max() <= 1.0 and audio[400] == pytest.approx(0.5, abs=0.02)
    assert tts.load().args == {"lang_code": "a", "repo_id": ref.KOKORO_REPO, "device": "cpu"}
    tts.render("zip code zero two one three nine", "am_michael", 1.15)
    tts.render("zip code zero two one three eight", "am_michael", 1.15)
    first, again, other = engines["seeds"]
    assert first == again and first != other, "the seed depends on the text, voice and rate only"
    with pytest.raises(ValueError):
        tts.render("hello", "bf_emma", 1.0)


def test_missing_requirements_lists_everything_without_loading(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ref.importlib.util, "find_spec", lambda name: None if name == "torch" else object())
    assert ref.missing_requirements() == [f"package torch is not installed ({ref.INSTALL_HINT})"]
    monkeypatch.setattr(ref.importlib.util, "find_spec",
                        lambda name: None if name in (ref.SPACY_MODEL, ref.CURATED) else object())
    monkeypatch.setattr(ref, "_cached_file", lambda repo, name: None if repo.endswith("small.en") else "/cache/x")
    problems = ref.missing_requirements()
    assert len(problems) == 2 and "faster-whisper-small.en" in problems[0] and ref.SPACY_MODEL in problems[1]


@pytest.mark.skipif(sys.platform == "win32", reason="the PATH below is POSIX")
def test_measure_refuses_in_one_message_when_the_engines_are_not_ready(tmp_path: Path):
    """In this sandbox the reference packages are absent: exit 2, a message naming what is missing, no traceback,
    nothing written."""
    if not ref.missing_requirements():
        pytest.skip("the reference engines are installed here")
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run([sys.executable, "-m", "policyear.measure", "--out", str(tmp_path / "m")],
                          capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr, proc.stderr
    assert "reference engines are not ready" in proc.stderr and "make venv-reference" in proc.stderr
    assert "PowerShell steps in MEASURE.md" in proc.stderr
    assert not (tmp_path / "m").exists()


def test_measure_writes_scoreable_runs_and_a_timing_file(tmp_path: Path):
    """The same steps on the fixture backend: skeleton bench, one render, every model timed through G.711."""
    timing = run_measure(tmp_path / "m", backend="fixture", utts=8, timing_clips=6, models=("tiny.en", "base.en"))
    assert json.loads((tmp_path / "m" / "timing.json").read_text(encoding="utf-8")) == timing
    assert timing["clips"] == {"tiny.en": 6, "base.en": 6} and timing["budget_h"] is None, "small.en not timed"
    assert all(v >= 0 for v in timing["s_per_clip"].values())
    assert timing["packages"]["numpy"] == np.__version__ and set(timing["packages"]) >= {
        "torch", "kokoro", "faster-whisper", "ctranslate2", "transformers", "huggingface-hub"}
    bench = json.loads((tmp_path / "m" / "bench" / "bench.json").read_text(encoding="utf-8"))
    assert bench["utts"] == 8 and bench["reruns"] == 2 and bench["channels"] == ["clean16k", "g711_loss2"]
    score = score_run(tmp_path / "m" / "timing" / "dataset", tmp_path / "m" / "timing" / "runs" / "base.en", "all")
    assert score.clips == 6 and score.provenance is not None and score.provenance.channels == ("g711",)


def test_the_budget_is_recosted_from_the_measured_speeds():
    hours = budget_hours({"tiny.en": 0.6, "base.en": 1.2, "small.en": 6.0}, 6.0)
    # 200 x 0.6, 3,000 x 1.2, 200 x 6.0 decodes and 200 renders x 6 s, in hours (no calibration reruns)
    assert hours == {"tiny.en": 0.033, "base.en": 1.0, "small.en": 0.333, "render": 0.333, "total": 1.699}


def test_the_full_run_adds_the_timing_run_to_its_bench(tmp_path: Path):
    timing = {"s_per_clip": {"base.en": 1.5}, "clips": {"base.en": 100}, "render_s_per_clip": 5.9, "budget_h": None}
    (tmp_path / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
    data = run_full(tmp_path / "full", tmp_path / "timing.json", backend="fixture", utts=8, reruns=1)
    saved = json.loads((tmp_path / "full" / "bench.json").read_text(encoding="utf-8"))
    assert saved == data and data["timing"]["s_per_clip"] == {"base.en": 1.5}
    assert data["timing"]["clips"]["base.en"] == 100
    assert data["channels"] == ["g711_snr10", "g711_loss2"] and data["sweep"] is None, "the sweep is for reference"
    assert data["timing"]["budget_h"] is None, "a timing run without every model gives no budget"


def test_the_full_run_recomputes_the_budget_instead_of_copying_the_timing_files(tmp_path: Path):
    """measure/day1/timing.json holds the old plan's 7.87 h; the full run's bench.json carries the
    budget of the full run's plan at the same speeds (1.794 h on the measure/day1 timings: 3,000 base.en decodes, no
    calibration reruns)."""
    speeds, render = {"tiny.en": 0.9487, "base.en": 1.4765, "small.en": 3.2657}, 5.932
    timing = {"s_per_clip": speeds, "clips": dict.fromkeys(speeds, 100), "render_s_per_clip": render,
              "budget_h": {"base.en": 5.58, "small.en": 1.45, "tiny.en": 0.84, "total": 7.87}}
    (tmp_path / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
    data = run_full(tmp_path / "full", tmp_path / "timing.json", backend="fixture", utts=8, reruns=1)
    assert data["timing"]["budget_h"] == budget_hours(speeds, render)
    assert data["timing"]["budget_h"]["total"] == pytest.approx(1.794, abs=0.001)


@pytest.mark.skipif(importlib.util.find_spec("faster_whisper") is None, reason="faster-whisper not installed")
def test_the_installed_faster_whisper_takes_every_option_we_pass():
    from faster_whisper import WhisperModel

    init = inspect.signature(WhisperModel.__init__).parameters
    call = inspect.signature(WhisperModel.transcribe).parameters
    assert {"device", "compute_type", "cpu_threads", "local_files_only"} <= set(init)
    assert {"language", "beam_size", "temperature", "condition_on_previous_text", "vad_filter",
            "without_timestamps", "initial_prompt"} <= set(call)


def test_pack_zips_the_folder_without_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "day1"
    (out / "bench" / "runs" / "r1").mkdir(parents=True)
    (out / "timing.json").write_text("{}\n", encoding="utf-8")
    (out / "bench" / "runs" / "r1" / "transcripts.jsonl").write_text("{}\n", encoding="utf-8")
    (out / "bench" / "clip.wav").write_bytes(b"RIFF")
    (out / "bench" / "LOUD.WAV").write_bytes(b"RIFF")
    monkeypatch.chdir(tmp_path)
    assert main(["--pack", "--out", str(out)]) == 0
    with zipfile.ZipFile(tmp_path / "measure-day1.zip") as zf:
        assert sorted(zf.namelist()) == ["measure/day1/bench/runs/r1/transcripts.jsonl", "measure/day1/timing.json"]
    archive, count = pack(out, tmp_path / "other.zip")
    assert archive == tmp_path / "other.zip" and count == 2


def test_measure_refusals_are_one_line_unless_debugging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]):
    monkeypatch.delenv("POLICYEAR_DEBUG", raising=False)
    assert main(["--pack", "--out", str(tmp_path / "absent")]) == 2
    err = capsys.readouterr().err
    assert "is not a folder" in err and "Traceback" not in err
    monkeypatch.setenv("POLICYEAR_DEBUG", "1")
    assert main(["--pack", "--out", str(tmp_path / "absent")]) == 2
    assert "Traceback" in capsys.readouterr().err


def _find_spec_without(*absent: str) -> Any:
    real = importlib.util.find_spec
    present = (ref.SPACY_MODEL, ref.CURATED, "pip", "torch", "kokoro", "faster_whisper", "huggingface_hub")
    return lambda name: None if name in absent else (object() if name in present else real(name))


def test_the_spacy_model_is_refused_in_one_line_even_when_downloads_are_allowed(monkeypatch: pytest.MonkeyPatch):
    """Misaki runs `spacy download` itself when the model is missing, which needs pip and GitHub; the first
    measurement got a raw traceback from it. Refuse first, with the pinned wheel to install."""
    monkeypatch.setenv(ref.ALLOW_DOWNLOAD, "1")
    monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without(ref.SPACY_MODEL))
    with pytest.raises(BackendUnavailable) as err:
        ref._require_spacy_model()
    assert "\n" not in str(err.value) and "--no-deps" in str(err.value) and ref.SPACY_WHEEL in str(err.value)


def test_the_spacy_wheel_is_the_pinned_3_7_1_with_its_hash():
    assert ref.SPACY_WHEEL.startswith("https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f81")
    assert ref.SPACY_WHEEL.endswith("#sha256=86cc141f63942d4b2c5fcee06630fd6f904788d2f0ab005cce45aadb8fb73889")


def test_fetch_installs_the_spacy_model_with_this_pip_and_no_deps(monkeypatch: pytest.MonkeyPatch):
    installed: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> Any:
        installed.append(argv)
        monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without(ref.CURATED))
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without(ref.SPACY_MODEL, ref.CURATED))
    monkeypatch.setattr(ref.subprocess, "run", run)
    assert "installed" in ref.install_spacy_model("/venv/python")
    assert installed == [["/venv/python", "-m", "pip", "install", "--no-deps", ref.SPACY_WHEEL]]
    assert ref.install_spacy_model("/venv/python").endswith("already installed") and len(installed) == 1


def test_fetch_without_pip_or_with_a_failing_pip_says_what_to_run(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without(ref.SPACY_MODEL, "pip"))
    with pytest.raises(BackendUnavailable, match=r"has no pip; run `uv pip install --python /venv/python --no-deps"):
        ref.install_spacy_model("/venv/python")
    monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without(ref.SPACY_MODEL))
    monkeypatch.setattr(ref.subprocess, "run",
                        lambda argv, **kw: types.SimpleNamespace(returncode=1, stderr="x\nERROR: no network\n"))
    with pytest.raises(BackendUnavailable, match=r"\(ERROR: no network\); run `/venv/python -m pip install --no-deps"):
        ref.install_spacy_model("/venv/python")


def test_measure_fetch_refusal_is_one_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv(ref.ALLOW_DOWNLOAD, "0")  # --fetch sets it to 1; restored after the test
    monkeypatch.delenv("POLICYEAR_DEBUG", raising=False)

    def refuse() -> str:
        raise BackendUnavailable("spaCy model en_core_web_sm is not installed and this venv has no pip; run x")

    monkeypatch.setattr(ref, "install_spacy_model", refuse)
    assert main(["--fetch"]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "has no pip" in err and "Traceback" not in err


def test_a_broken_spacy_curated_transformers_is_refused_with_the_uninstall(
    engines: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    """Misaki[en] installs it; on torch 2.16 it fails at import (torch.jit.script is gone) and Kokoro never uses it."""
    real_import = importlib.import_module

    def import_module(name: str) -> Any:
        if name == ref.CURATED:
            raise AttributeError("module 'torch.jit' has no attribute 'script'")
        return real_import(name)

    monkeypatch.setattr(ref.importlib.util, "find_spec", _find_spec_without())
    monkeypatch.setattr(ref.importlib, "import_module", import_module)
    problems = [p for p in ref.missing_requirements() if "curated" in p]
    assert len(problems) == 1 and ref.CURATED_UNINSTALL in problems[0] and "torch.jit" in problems[0]
    with pytest.raises(BackendUnavailable, match="uninstall it"):
        ref.KokoroTTS().load()
