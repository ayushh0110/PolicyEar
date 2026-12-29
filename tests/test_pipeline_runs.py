"""Pipeline plumbing on the fixture backend: the STT memo, text-only reuse, and its refusals."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from policyear.generate import generate_dataset
from policyear.pipeline import clip_seed, transcribe_dataset
from policyear.render import render_dataset
from policyear.runs import read_run


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = generate_dataset(tmp_path_factory.mktemp("ds") / "ds", n=12, seed=4).root
    render_dataset(root, "fixture")
    return root


def _decodes(run: Path) -> int:
    return int(json.loads((run / "run.json").read_text())["stt_decodes"])


def test_clip_seeds_differ_by_clip_channel_and_run_seed():
    seeds = {clip_seed(s, c, ch) for s in (0, 1) for c in ("aa", "bb") for ch in ("g711", "g711_loss2")}
    assert len(seeds) == 8 and clip_seed(0, "aa", "g711") == clip_seed(0, "aa", "g711")


def test_the_memo_skips_identical_inputs_and_changes_no_transcript(dataset: Path, tmp_path: Path):
    cache: dict[str, str] = {}
    chans = ("clean16k", "g711_loss2")
    first = transcribe_dataset(dataset, "fixture", "base", chans, 0, tmp_path / "a", stt_cache=cache)
    again = transcribe_dataset(dataset, "fixture", "base", chans, 1, tmp_path / "b", stt_cache=cache)
    fresh = transcribe_dataset(dataset, "fixture", "base", chans, 1, tmp_path / "c")
    assert _decodes(first) == 24 and _decodes(again) == 12, "clean16k ignores the seed, so only g711_loss2 decodes"
    assert read_run(again)[1] == read_run(fresh)[1]


def test_text_only_configs_reuse_the_base_run_and_refuse_anything_else(dataset: Path, tmp_path: Path):
    base = transcribe_dataset(dataset, "fixture", "base", ("g711",), 0, tmp_path / "base")
    cast = transcribe_dataset(dataset, "fixture", "zip_int_cast", ("g711",), 0, tmp_path / "cast", from_run=base)
    assert _decodes(cast) == 0
    with pytest.raises(ValueError):
        transcribe_dataset(dataset, "fixture", "zip_int_cast", ("g711",), 0, tmp_path / "x")
    with pytest.raises(ValueError):
        transcribe_dataset(dataset, "fixture", "zip_int_cast", ("g711",), 3, tmp_path / "y", from_run=base)
    with pytest.raises(ValueError):
        transcribe_dataset(dataset, "fixture", "zip_int_cast", ("g711",), 0, tmp_path / "z", from_run=cast)


def test_a_case_needing_a_missing_capability_is_refused(dataset: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="n/a"):
        transcribe_dataset(dataset, "fixture", "beam_narrow", ("g711",), 0, tmp_path / "beam")


def test_worker_processes_give_the_same_run_and_leave_every_per_clip_output(tmp_path: Path):
    ds = generate_dataset(tmp_path / "ds", n=12, seed=2).root
    render_dataset(ds, "fixture")
    one = transcribe_dataset(ds, "fixture", "base", ("g711_loss2",), 1, tmp_path / "one", workers=1)
    two = transcribe_dataset(ds, "fixture", "base", ("g711_loss2",), 1, tmp_path / "two", workers=2)
    assert (one / "transcripts.jsonl").read_bytes() == (two / "transcripts.jsonl").read_bytes()
    names = [sorted(p.name for p in (run / "clips").glob("*.json")) for run in (one, two)]
    assert names[0] == names[1] and len(names[0]) == 12
    again = transcribe_dataset(ds, "fixture", "base", ("g711_loss2",), 1, tmp_path / "two", workers=2)
    assert json.loads((again / "run.json").read_text(encoding="utf-8"))["stt_decodes"] == 0, "all reused"


def test_a_resume_takes_no_output_decoded_with_another_engine_signature(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch):
    """The per-clip key holds the backend's decode signature, so a package upgrade or a
    changed setting between two sessions decodes every clip again instead of mixing old and new outputs."""
    from policyear.backends.fixture import FixtureSTT

    ds = generate_dataset(tmp_path / "ds", n=12, seed=2).root
    render_dataset(ds, "fixture")
    run = transcribe_dataset(ds, "fixture", "base", ("g711",), 0, tmp_path / "run")
    assert _decodes(transcribe_dataset(ds, "fixture", "base", ("g711",), 0, tmp_path / "run")) == 0
    monkeypatch.setattr(FixtureSTT, "decode_signature", lambda self, threads: "another engine version")
    assert _decodes(transcribe_dataset(ds, "fixture", "base", ("g711",), 0, run)) == 12


def test_the_decode_signature_is_read_once_per_run(dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The signature reads package metadata and the weights cache, so it is computed once
    per run, not once per clip and channel."""
    from policyear.backends.fixture import FixtureSTT

    calls: list[int] = []

    def signature(self: FixtureSTT, threads: int) -> str:
        calls.append(threads)
        return "sig"

    monkeypatch.setattr(FixtureSTT, "decode_signature", signature)
    run = transcribe_dataset(dataset, "fixture", "base", ("g711", "g711_loss2"), 0, tmp_path / "run")
    assert _decodes(run) == 24 and len(calls) == 1


def test_a_render_plan_from_another_engine_or_trim_setting_is_not_resumed(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch):
    from policyear import render
    from policyear.backends.fixture import FixtureTTS

    ds = generate_dataset(tmp_path / "ds", n=12, seed=2).root
    out = render_dataset(ds, "fixture")
    plan = (out / "plan.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(plan[0]) == {"render": render.render_settings(FixtureTTS())}
    marker = out / f"{json.loads(plan[1])['clip_id']}.wav"
    marker.write_bytes(b"stale")
    render_dataset(ds, "fixture")
    assert marker.read_bytes() == b"stale", "same plan: the wav is kept"
    monkeypatch.setattr(render, "EDGE_MARGIN_MS", 30)
    render_dataset(ds, "fixture")
    assert marker.read_bytes() != b"stale", "another trim setting: every wav is rendered again"
    marker.write_bytes(b"stale")
    monkeypatch.setattr(FixtureTTS, "signature", lambda self: "another engine version")
    render_dataset(ds, "fixture")
    assert marker.read_bytes() != b"stale"


def test_worker_threads_split_the_cores_between_the_workers(monkeypatch: pytest.MonkeyPatch):
    """Each worker process gets cores // workers threads (at least one), unless
    POLICYEAR_CPU_THREADS says otherwise; the decode threads go into the resume key."""
    from policyear.backends import CPU_THREADS, cap_threads, worker_threads
    from policyear.pipeline import decode_threads

    monkeypatch.delenv(CPU_THREADS, raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    assert [worker_threads(w) for w in (1, 2, 4, 8)] == [4, 2, 1, 1]
    assert decode_threads(1) == 0 and decode_threads(2) == 2, "one process keeps the engine's default"
    monkeypatch.setenv(CPU_THREADS, "3")
    assert worker_threads(2) == 3 and decode_threads(1) == 3
    for name in (CPU_THREADS, "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    cap_threads(1)
    assert os.environ[CPU_THREADS] == "1" and os.environ["OMP_NUM_THREADS"] == "1"
