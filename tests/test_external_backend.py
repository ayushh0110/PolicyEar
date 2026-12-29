"""The plug-in path: an external STT named as module:factory decodes the reference renders through the same pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from policyear.backends import BackendUnavailable, get_backends
from policyear.generate import generate_dataset
from policyear.pipeline import transcribe_dataset
from policyear.render import render_dataset
from policyear.runs import read_run


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    """A small dataset rendered by the fixture backend and placed where the reference renders go."""
    root = generate_dataset(tmp_path / "ds", n=6, seed=0).root
    render_dataset(root, "fixture", voices=("tone",), rates=(1.0,))
    shutil.copytree(root / "audio" / "fixture", root / "audio" / "reference")
    return root


def test_an_external_stt_gives_the_same_transcripts_as_the_engine_it_wraps(dataset: Path, tmp_path: Path):
    chans = ("g711_snr10",)
    ours = transcribe_dataset(dataset, "fixture", "base", chans, 0, tmp_path / "fixture")
    theirs = transcribe_dataset(dataset, "external", "base", chans, 0, tmp_path / "external",
                                stt_model="plugin_stt:factory")
    info, transcripts = read_run(theirs)
    assert (info.backend, info.stt_model, info.representative) == ("external", "toy-1", False)
    assert transcripts == read_run(ours)[1]


def test_the_external_backend_names_what_is_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("POLICYEAR_EXTERNAL_STT", raising=False)
    with pytest.raises(BackendUnavailable, match="module:factory"):
        get_backends("external")
    with pytest.raises(BackendUnavailable, match="cannot load"):
        get_backends("external", "no_such_module_here:factory")
    with pytest.raises(BackendUnavailable, match="lacks name, model"):
        get_backends("external", "plugin_stt:broken")
    monkeypatch.setenv("POLICYEAR_EXTERNAL_STT", "plugin_stt:factory")
    assert get_backends("external")[1].model == "toy-1"


def test_the_external_backend_renders_nothing():
    tts, _ = get_backends("external", "plugin_stt:factory")
    with pytest.raises(BackendUnavailable, match="--backend reference"):
        tts.render("hello", "x", 1.0)
