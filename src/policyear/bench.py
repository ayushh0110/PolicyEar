"""Whole benchmark in one call: generate, render, transcribe every config and unchanged test rerun, gate on held-out
with the paired sign-flip test (nothing is calibrated), print the tables, write bench.json. Each run is transcribed
only on the split it is judged on."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from policyear.attribution import error_causes
from policyear.audio import CLIPS_FILE, audio_dir, read_clips, write_atomic
from policyear.backends import LABELS, STTBackend, get_backends
from policyear.baselines import ENTITY_WEIGHT
from policyear.catalogue import load_catalogue
from policyear.channel import CHANNELS
from policyear.configs import CASES, CONFIGS, Case, requires
from policyear.construction import vad_cut_check
from policyear.dataset import MANIFEST, read_utterances
from policyear.extract import DIGIT_TYPES, SUPPORTED_TYPES
from policyear.gate import GATES, GateOutcome, decide
from policyear.generate import generate_dataset
from policyear.pipeline import SttCache, transcribe_dataset
from policyear.render import render_dataset
from policyear.report import (
    CELL_LEGEND,
    CRITERIA,
    CRITERIA_CHANNEL,
    CRITERIA_NOTE,
    STABILITY_NOTE,
    Edge,
    GateRow,
    bootstrap_draws,
    criteria_from_cells,
    criteria_from_sweep,
    edge_counts,
    format_edges,
    format_gate_table,
    format_stability,
    rerun_criteria,
    stability,
)
from policyear.runs import read_run
from policyear.score import RunScore, resample, score_run
from policyear.sealed import verify_sealed
from policyear.templates import DEFAULT_BANK
from policyear.thresholds import ALPHA, GATE_M, ROOM, RULE, UNIT

# Voices per backend for a bench: the sandbox skeleton uses one voice, the reference engines both, alternating over
# each split's utterances so each utterance is rendered once; every bench uses
# rate 1.0. Override with voices= / rates=.
BENCH_VOICES = {"fixture": ("tone",), "sandbox": ("en-us",), "reference": ("af_heart", "am_michael")}
BENCH_RATES = (1.0,)
BASE_SEED = 0
# The model-size rows of the silent-error sweep: the bench's own model on every channel, and
# these models on the stated sample, all on the held-out split.
SWEEP_SAMPLE = {"tiny.en": ("g711", "g711_snr10"), "small.en": ("g711", "g711_snr10")}
CRITERIA_RUN = {"backend": "reference", "utts": 200, "reruns": 5}
VERDICTS = ("regression", "pass", "no_verdict")
THRESHOLD_RULE = {"rule": RULE, "alpha": ALPHA, "m": dict(GATE_M), "unit": UNIT, "room": ROOM}
WHISPER_WINDOW_S, CLIP_BOUND_S = 30.0, 28.0


@dataclass(frozen=True)
class BenchReport:
    out: Path            # holds bench.json, dataset/, audio, runs/
    data: dict           # the content of bench.json
    text: str            # what `policyear bench` prints


def run_bench(
    backend: str,
    workdir: Path,
    utts: int = 200,
    reruns: int = 5,
    channels: Sequence[str] = ("g711_snr10", "g711_loss2"),
    seed: int = 0,
    workers: int = 1,
    stt_model: str | None = None,
    voices: Sequence[str] | None = None,
    rates: Sequence[float] | None = None,
    templates: Path | None = None,
    expect_sha256: str | None = None,
    sweep: bool | None = None,
) -> BenchReport:
    """Generate, render, transcribe the base, `reruns` unchanged test reruns (held-out, seeds reruns + 1 to
    2 * reruns) and every case (held-out), decide each case with every gate, and write bench.json; returns what
    `policyear bench` prints. No calibration rerun is run: every gate is the paired sign-flip test at decision time.
    sweep (default: on for the reference backend) adds the silent-error sweep runs.

    Run again with the same workdir it resumes: the dataset is kept when its manifest matches the arguments, every
    render and run picks up its finished clips, and bench.json is written last."""
    started = time.monotonic()
    if expect_sha256 is not None:
        verify_sealed(templates or DEFAULT_BANK, expect_sha256)  # before anything is written
    if reruns < 1:
        raise ValueError("a bench needs at least one unchanged test rerun")
    channels = tuple(channels)
    workdir = Path(workdir)
    _, stt = get_backends(backend, stt_model)
    (workdir / "bench.json").unlink(missing_ok=True)
    dataset = _dataset(workdir, utts, seed, templates, expect_sha256)
    voices, rates = tuple(voices or BENCH_VOICES[backend]), tuple(rates or BENCH_RATES)
    render_started = time.monotonic()
    render_dataset(dataset, backend, voices, rates, workers=workers, alternate_voices=True)
    render_s = time.monotonic() - render_started
    runs_dir = workdir / "runs"
    cache: SttCache = {}

    def transcribe(config: str, chans: tuple[str, ...], run_seed: int, name: str, base: Path | None,
                   splits: tuple[str, ...] = ("heldout",), model: str | None = stt_model) -> Path:
        return transcribe_dataset(dataset, backend, config, chans, run_seed, runs_dir / name, stt_model=model,
                                  workers=workers, from_run=base, stt_cache=cache, splits=splits)

    base_run = transcribe("base", channels, BASE_SEED, "base", None, ("dev", "heldout"))
    seeds = rerun_seeds(reruns)
    tests = [transcribe("base", channels, s, f"test-{s}", None) for s in seeds["test"]]
    ctx = _Gating(dataset, base_run, tests)
    results = [_decide_case(_case_run(case, stt, channels, transcribe, base_run), ctx) for case in CASES]
    swept = _sweep(transcribe, ctx, channels, stt.model) if (backend == "reference" if sweep is None else sweep) \
        else None
    data = _bench_data(
        backend=backend, utts=utts, reruns=reruns, channels=channels, stt_model=stt.model,
        sealed=expect_sha256 is not None, ctx=ctx, results=results, started=started, workdir=workdir,
        seeds=seeds, dataset=dataset, rates=rates, swept=swept, render_s=render_s,
    )
    code = code_version()
    data.update(_measured_extras(ctx, results, channels, stt.model, workdir / "runs",
                                 vad_cut_check(dataset, backend, CHANNELS, VAD_CHECK_SEEDS)
                                 if backend == "reference" else None))
    data["provenance"] = {"decoded_by": code, "scored_by": code}
    text = _format(data, [r.row for r in results], {r.row.case: r.why for r in results})
    write_atomic(workdir / "bench.json", json.dumps(data, indent=1, sort_keys=True) + "\n")
    return BenchReport(out=workdir, data=data, text=text)


def rerun_seeds(reruns: int) -> dict[str, list[int]]:
    """bench.json's rerun_seeds: no calibration reruns, and the test reruns at the seeds the first rule (sd-M) gave
    them, after its calibration seeds (reruns + 1 to 2 * reruns), so a bench decided by sd-M and one decided now
    judge the same reruns."""
    return {"calibration": [], "test": list(range(BASE_SEED + 1 + reruns, BASE_SEED + 1 + 2 * reruns))}


def _dataset(workdir: Path, utts: int, seed: int, templates: Path | None, expect_sha256: str | None) -> Path:
    """workdir/dataset, kept when its manifest matches these arguments; otherwise generated again, and the runs made
    on the old one removed (its audio goes with the dataset directory)."""
    root = workdir / "dataset"
    bank_sha = hashlib.sha256((templates or DEFAULT_BANK).read_bytes()).hexdigest()
    manifest = root / MANIFEST
    if manifest.is_file():
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if (doc.get("seed"), doc.get("n"), doc.get("templates_sha256")) == (seed, utts, bank_sha):
            return root
    if (workdir / "runs").exists():
        shutil.rmtree(workdir / "runs")
    return generate_dataset(root, n=utts, seed=seed, templates=templates, expect_sha256=expect_sha256).root


SweepRows = dict[str, dict[str, dict[str, dict[str, int]]]]
Swept = tuple[SweepRows, dict, dict]  # sweep, sweep_sample, sweep_joined (bench.json keys)


def _sweep(transcribe: Transcribe, ctx: _Gating, channels: tuple[str, ...], model: str) -> Swept:
    """The silent-error sweep on held-out: the bench's model on every channel (the gate channels from the base run,
    the others from one more run), and the SWEEP_SAMPLE models on their channels. Returns (sweep, sweep_sample,
    sweep_joined): slot counts, what each model ran on, and the digit-group join counts of each cell."""
    scores = {chan: ctx.base_score((chan,)) for chan in channels}
    others = tuple(c for c in CHANNELS if c not in channels)
    if others:
        extra = transcribe("base", others, BASE_SEED, f"sweep-{model}", None, ("heldout",), model)
        scores.update({chan: score_run(ctx.dataset, extra, "heldout", (chan,)) for chan in others})
    by_model = {model: {chan: scores[chan] for chan in CHANNELS}}
    sample = {model: {"channels": list(CHANNELS), "split": "heldout"}}
    for other, chans in SWEEP_SAMPLE.items():
        if other == model:
            continue
        run = transcribe("base", chans, BASE_SEED, f"sweep-{other}", None, ("heldout",), other)
        by_model[other] = {chan: score_run(ctx.dataset, run, "heldout", (chan,)) for chan in chans}
        sample[other] = {"channels": list(chans), "split": "heldout"}
    rows = {m: {chan: _slot_rows(sc) for chan, sc in cells.items()} for m, cells in by_model.items()}
    joined = {m: {chan: {t: j.as_dict() for t, j in sc.joins.items()} for chan, sc in cells.items()}
              for m, cells in by_model.items()}
    return rows, sample, joined


def _slot_rows(score: RunScore) -> dict[str, dict[str, int]]:
    return {t: c.as_dict() for t, c in score.slots.items()}


@dataclass(frozen=True)
class _CaseResult:
    row: GateRow
    why: dict[str, str]                         # gate -> reason for its decision
    deltas: dict[str, dict[str, float]]         # gate -> metric -> candidate minus base
    thresholds: dict[str, dict[str, float | None]]  # gate -> metric -> rise to block (None: untestable)
    p_values: dict[str, dict[str, float]]       # gate -> metric -> sign-flip p on this row
    k: dict[str, int | None]                    # gate -> Tarone's K on this row (None: no verdict)


def _bench_data(
    *, backend: str, utts: int, reruns: int, channels: tuple[str, ...], stt_model: str, sealed: bool,
    ctx: _Gating, results: list[_CaseResult], started: float, workdir: Path, seeds: dict[str, list[int]],
    dataset: Path, rates: tuple[float, ...], swept: Swept | None, render_s: float,
) -> dict:
    """The content of bench.json."""
    silent = {"base": {ch: _slot_rows(ctx.base_score((ch,))) for ch in channels}}
    return {
        "backend": backend,
        "label": LABELS[backend],
        "representative": backend == "reference",
        "utts": utts,
        "reruns": reruns,
        "rerun_seeds": seeds,
        "channels": list(channels),
        "stt_model": stt_model,
        "sealed": sealed,
        "slot_types_scored": list(SUPPORTED_TYPES),
        "render": _render_info(dataset, backend, rates),
        "clip_seconds": _clip_seconds(dataset, backend),
        "silent_errors": silent,
        "format_joined": {ch: {t: j.as_dict() for t, j in ctx.base_score((ch,)).joins.items()} for ch in channels},
        "zip_prefix_status": load_catalogue().zip_prefix_status,  # decides which wrong ZIPs count as silent
        "sweep": swept[0] if swept else None,
        "sweep_sample": swept[1] if swept else None,
        "sweep_joined": swept[2] if swept else None,
        **_decisions(ctx, results, channels, backend, utts, reruns, swept, stt_model),
        "threshold_rule": THRESHOLD_RULE,
        "timing": {"elapsed_s": round(time.monotonic() - started, 1), "stt_decodes": _decodes(workdir / "runs"),
                   "render_s": round(render_s, 1), "runs": _run_timing(workdir / "runs")},
        "out": str(workdir),
    }


def _decisions(
    ctx: _Gating, results: list[_CaseResult], channels: tuple[str, ...], backend: str, utts: int, reruns: int,
    swept: Swept | None, stt_model: str,
) -> dict:
    """The part of bench.json the gates decide: everything the entity weight can change (`policyear table
    --entity-weight` recomputes exactly this)."""
    verdicts = _rerun_verdicts(ctx, channels)
    rows = [r.row for r in results]
    return {
        "entity_weight": ctx.entity_weight,
        "gate_table": [
            {"case": r.row.case, "kind": r.row.kind, "layer": c.layer, "construction": r.row.construction,
             "block": r.row.block, "cells": r.row.cells, "why": r.why, "stability": r.row.stability,
             "deltas": r.deltas, "thresholds": r.thresholds, "p_values": r.p_values, "k": r.k, "note": r.row.note}
            for r, c in zip(results, CASES, strict=True)
        ],
        "edge": {g: e.as_dict() for g, e in edge_counts(rows).items()},
        "rerun_verdicts": verdicts,
        "rerun_blocks": {g: _blocks_if_decided(v) for g, v in verdicts.items()},
        "criteria": _criteria(backend, utts, reruns, verdicts.get("policyear"), rows, swept, stt_model),
    }


def table(workdir: Path, entity_weight: float | None = None) -> str:
    """`policyear table`: the bench's tables from its bench.json. With an entity weight other than the one the
    bench ran with, every run on disk is scored again at that weight and every gate decided again (only the entity
    gate can change); nothing is transcribed and bench.json is left as it is."""
    workdir = Path(workdir)
    data = json.loads((workdir / "bench.json").read_text(encoding="utf-8"))
    if entity_weight is not None and entity_weight != data["entity_weight"]:
        if entity_weight <= 0:
            raise ValueError(f"the entity weight must be positive, got {entity_weight}")
        runs = workdir / "runs"
        seeds = data["rerun_seeds"]
        ctx = _Gating(workdir / "dataset", runs / "base", [runs / f"test-{s}" for s in seeds["test"]], entity_weight)
        results = [_decide_case(_rerun_case(case, row, runs, tuple(data["channels"])), ctx)
                   for case, row in zip(CASES, data["gate_table"], strict=True)]
        swept = (data["sweep"], data["sweep_sample"], data["sweep_joined"]) if data["sweep"] else None
        data = {**data, **_decisions(ctx, results, tuple(data["channels"]), data["backend"], data["utts"],
                                     data["reruns"], swept, data["stt_model"])}
    rows = [GateRow(r["case"], r["kind"], r["layer"], r["construction"], r["block"], r["stability"], r["note"],
                    r["cells"]) for r in data["gate_table"]]
    return _format(data, rows, {r["case"]: r["why"] for r in data["gate_table"]})


# Seeds for the end-of-turn construction check: the bench's seed 0 and the reruns' 1 to 10.
VAD_CHECK_SEEDS = tuple(range(BASE_SEED, BASE_SEED + 11))
# What rescoring keeps from the stored bench.json: measured when the audio was rendered and decoded, not by scoring.
DECODE_TIME_KEYS = ("render", "clip_seconds", "timing", "sealed", "label", "representative", "out")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def code_version() -> dict:
    """The code that produces a number: the git commit of this checkout (None outside git), whether src/ differs from
    it, and the sha256 of every file under src/policyear, which identifies the code without git too."""
    src = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(p for p in src.rglob("*") if p.is_file() and p.suffix in (".py", ".json")
                       and "__pycache__" not in p.parts):
        digest.update(path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout.strip()

    commit = git("rev-parse", "--short=7", "HEAD")
    status = git("status", "--porcelain", "--", "src") if commit else None
    return {"commit": commit, "src_dirty": bool(status) if status is not None else None,
            "src_sha256": digest.hexdigest()}


def rescore(workdir: Path, out: Path | None = None, decoded_by: str | None = None) -> BenchReport:
    """`policyear rescore`: score every run on disk again with the code as it is now and write bench.json (to `out`,
    default the bench's own). Nothing is transcribed. Everything the transcripts decide is recomputed: the slot and
    silent-error tables, digit-group joins, the sweep, every gate decision, stability, edges, criteria, error causes;
    what was measured at decode time (renders, clip lengths, timing) is kept, and so is the end-of-turn construction
    check when the rendered audio is not on disk (it needs the wavs). decoded_by names the commit that decoded the
    runs when the stored bench.json does not (one written before provenance was recorded)."""
    workdir = Path(workdir)
    old = json.loads((workdir / "bench.json").read_text(encoding="utf-8"))
    runs, dataset, channels = workdir / "runs", workdir / "dataset", tuple(old["channels"])
    # The gate needs no calibration reruns, so a bench that ran them (sd-M) is rescored without them; its test
    # reruns are the same runs at the same seeds.
    seeds = {"calibration": [], "test": list(old["rerun_seeds"]["test"])}
    ctx = _Gating(dataset, runs / "base", [runs / f"test-{s}" for s in seeds["test"]], old["entity_weight"])
    results = [_decide_case(_rerun_case(case, row, runs, channels), ctx)
               for case, row in zip(CASES, old["gate_table"], strict=True)]

    def existing(config: str, chans: tuple[str, ...], run_seed: int, name: str, base: Path | None,
                 splits: tuple[str, ...] = ("heldout",), model: str | None = None) -> Path:
        info, _ = read_run(runs / name)
        if (info.config, info.channels, info.seed, info.stt_model) != (config, chans, run_seed, model):
            raise ValueError(f"run {name} is {info.config} on {info.channels} at seed {info.seed} with "
                             f"{info.stt_model}, not what the bench ran")
        return runs / name

    swept = _sweep(existing, ctx, channels, old["stt_model"]) if old.get("sweep") else None
    audio = audio_dir(dataset, old["backend"])
    has_audio = (audio / CLIPS_FILE).is_file() and all(
        (audio / f"{c.clip_id}.wav").is_file() for c in read_clips(dataset, old["backend"]))
    vad = vad_cut_check(dataset, old["backend"], CHANNELS, VAD_CHECK_SEEDS) if has_audio and old[
        "backend"] == "reference" else old.get("vad_cut_check")
    data = {
        **{k: old[k] for k in DECODE_TIME_KEYS if k in old},
        "backend": old["backend"], "utts": old["utts"], "reruns": old["reruns"], "rerun_seeds": seeds,
        "channels": list(channels), "stt_model": old["stt_model"], "slot_types_scored": list(SUPPORTED_TYPES),
        "silent_errors": {"base": {ch: _slot_rows(ctx.base_score((ch,))) for ch in channels}},
        "format_joined": {ch: {t: j.as_dict() for t, j in ctx.base_score((ch,)).joins.items()} for ch in channels},
        "zip_prefix_status": load_catalogue().zip_prefix_status,
        "sweep": swept[0] if swept else None,
        "sweep_sample": swept[1] if swept else None,
        "sweep_joined": swept[2] if swept else None,
        **_decisions(ctx, results, channels, old["backend"], old["utts"], old["reruns"], swept, old["stt_model"]),
        "threshold_rule": THRESHOLD_RULE,
        **_measured_extras(ctx, results, channels, old["stt_model"], runs, vad),
        "provenance": {"decoded_by": old.get("provenance", {}).get("decoded_by") or (
            {"commit": decoded_by, "src_dirty": None, "src_sha256": None} if decoded_by else None),
                       "scored_by": code_version()},
    }
    target = Path(out) if out is not None else workdir / "bench.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(target, json.dumps(data, indent=1, sort_keys=True) + "\n")
    text = _format(data, [r.row for r in results], {r.row.case: r.why for r in results})
    return BenchReport(out=workdir, data=data, text=text)


def bench_differences(stored: dict, rescored: dict, ignore: Sequence[str] = ("provenance", "out")) -> list[str]:
    """Where a rescored bench.json differs from the stored one: one line per differing key, naming the first path
    that differs (`policyear rescore --check`, part of make reproduce)."""
    def first(a: Any, b: Any, path: str) -> str | None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    return f"{path}.{key} only in {'the rescore' if key in b else 'the stored bench'}"
                found = first(a[key], b[key], f"{path}.{key}")
                if found:
                    return found
            return None
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return next((d for i, (x, y) in enumerate(zip(a, b, strict=True)) if (d := first(x, y, f"{path}[{i}]"))),
                        None)
        return None if a == b else f"{path}: stored {a!r}, rescored {b!r}"

    keys = sorted((set(stored) | set(rescored)) - set(ignore))
    return [d for k in keys if (d := first(stored.get(k), rescored.get(k), k))]


def _measured_extras(ctx: _Gating, results: list[_CaseResult], channels: tuple[str, ...], model: str, runs: Path,
                     vad: dict | None) -> dict:
    """bench.json's slot error counts behind the gate rows and reruns, the error causes, and the end-of-turn
    construction check (what the README quotes, computed here instead of by hand)."""
    base = ctx.base_score(channels)
    per_type = {t: {"n": c.n, "errors": c.errors} for t, c in base.slots.items()}
    cases = {}
    for r in results:
        run = runs / r.row.case
        if not (run / "run.json").is_file():
            continue
        info, _ = read_run(run)
        scored, base_on = ctx.score(run), ctx.base_score(info.channels)
        cases[r.row.case] = {"channels": list(info.channels),
                             "base": {t: c.errors for t, c in base_on.slots.items()},
                             "candidate": {t: c.errors for t, c in scored.slots.items()},
                             "n": {t: c.n for t, c in scored.slots.items()}}
    tests = {run.name: ctx.score(run, channels).silent_total.errors for run in ctx.test_runs}
    causes: dict[str, dict] = {"base": {split: error_causes(ctx.dataset, ctx.base_run, split, channels)
                                        for split in ("dev", "heldout")}}
    sweep_run = runs / f"sweep-{model}"
    if (sweep_run / "run.json").is_file():
        info, _ = read_run(sweep_run)
        causes[f"sweep-{model}"] = {"heldout": error_causes(ctx.dataset, sweep_run, "heldout", info.channels)}
    return {
        "slot_errors": {"base": per_type, "cases": cases, "test_reruns": tests},
        "error_causes": causes,
        "vad_cut_check": vad,
    }


def _rerun_case(case: Case, row: dict, runs: Path, channels: tuple[str, ...] | None = None) -> _CaseRun:
    """A case as the bench ran it, from its bench.json row and its run on disk."""
    if case.name != row["case"]:
        raise ValueError(f"bench.json row {row['case']!r} where {case.name!r} was expected")
    na = {why.removeprefix("n/a: ") for why in row["why"].values() if why.startswith("n/a: ")}
    if na:
        return _CaseRun(case, None, (), case.note, na.pop())
    run = runs / case.name
    info, _ = read_run(run)
    return _CaseRun(case, run, info.channels, _case_note(case, info.channels, channels or info.channels))


def _render_info(dataset: Path, backend: str, rates: tuple[float, ...]) -> dict:
    split = {u.utt_id: u.split for u in read_utterances(dataset).values()}
    per_voice: dict[str, dict[str, int]] = {}
    clips = read_clips(dataset, backend)
    for clip in clips:
        counts = per_voice.setdefault(clip.voice, {"dev": 0, "heldout": 0})
        counts[split[clip.utt_id]] += 1
    return {"clips": len(clips), "rates": list(rates), "per_voice": per_voice}


def _clip_seconds(dataset: Path, backend: str) -> dict:
    """Lengths of the rendered clips, from the audio itself."""
    seconds = []
    for clip in read_clips(dataset, backend):
        with wave.open(str(audio_dir(dataset, backend) / f"{clip.clip_id}.wav"), "rb") as src:
            seconds.append(src.getnframes() / src.getframerate())
    return {"clips": len(seconds), "max": round(max(seconds), 3) if seconds else 0.0,
            "over_28": sum(s > CLIP_BOUND_S for s in seconds), "over_30": sum(s > WHISPER_WINDOW_S for s in seconds)}


def _rerun_verdicts(ctx: _Gating, channels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """Per gate, how many unchanged test reruns (held-out) it blocks, passes, or reaches no verdict on."""
    base = ctx.base_score(channels)
    verdicts: dict[str, dict[str, int]] = {}
    for gate in GATES:
        counts = dict.fromkeys(VERDICTS, 0)
        for rerun in ctx.test_runs:
            counts[decide(base, ctx.score(rerun), gate).verdict] += 1
        verdicts[gate] = counts
    return verdicts


def _blocks_if_decided(counts: dict[str, int]) -> int | None:
    """The number of reruns a gate blocks, only when it reached a verdict on every one; None otherwise, so a gate
    that could not see never reads as '0 blocked'."""
    if counts["no_verdict"]:
        return None
    return counts["regression"]


def _criteria(backend: str, utts: int, reruns: int, policyear: dict[str, int] | None, rows: list[GateRow],
              swept: Swept | None, model: str) -> list[dict[str, str]]:
    """The 10 pre-registered criteria, each met, not met or not evaluated with its reason, from this bench's own
    cells, rerun verdicts and silent-error table; only for the run they were written for (CRITERIA_RUN)."""
    if (backend, utts, reruns) != tuple(CRITERIA_RUN.values()):
        why = "evaluated only for the reference backend at 200 utterances and 5 reruns"
        return [{"name": name, "status": "not evaluated", "why": why} for name in CRITERIA]
    g711 = swept[0].get(model, {}).get(CRITERIA_CHANNEL) if swept else None
    built = {**rerun_criteria(policyear, reruns), **criteria_from_cells(rows), **criteria_from_sweep(g711, model)}
    return [{"name": name, "status": built[name][0], "why": built[name][1]} for name in CRITERIA]


class _Gating:
    """Held-out scores per channel subset (a case such as no_resample runs on the telephony channels only, so its
    base is taken on the same subset), and the unchanged test reruns judged against the base."""

    def __init__(self, dataset: Path, base_run: Path, test_runs: list[Path], entity_weight: float = ENTITY_WEIGHT):
        self.dataset, self.base_run = dataset, base_run
        self.test_runs = test_runs
        self.entity_weight = entity_weight
        self._scores: dict[tuple[str, ...], RunScore] = {}
        self._resampled: dict[tuple[tuple[str, ...], int], RunScore] = {}
        self._draws: list[list[str]] | None = None

    @property
    def draws(self) -> list[list[str]]:
        """The bootstrap resamples of the held-out utterances, the same for every row and gate."""
        if self._draws is None:
            base = self.score(self.base_run)
            self._draws = bootstrap_draws([c.utt_id for c in base.per_clip])
        return self._draws

    def resampled_base(self, chans: tuple[str, ...], i: int) -> RunScore:
        if (chans, i) not in self._resampled:
            self._resampled[chans, i] = resample(self.base_score(chans), self.draws[i])
        return self._resampled[chans, i]

    def base_score(self, chans: tuple[str, ...]) -> RunScore:
        if chans not in self._scores:
            self._scores[chans] = self.score(self.base_run, chans)
        return self._scores[chans]

    def score(self, run: Path, chans: tuple[str, ...] | None = None) -> RunScore:
        """A run on held-out (on `chans`, default all of its channels), at this bench's entity weight."""
        return score_run(self.dataset, run, "heldout", chans, self.entity_weight)


Transcribe = Callable[..., Path]


@dataclass(frozen=True)
class _CaseRun:
    """One case as transcribed: its candidate run and the channels it is judged on, or why it is n/a here."""
    case: Case
    run: Path | None
    chans: tuple[str, ...]
    note: str
    na: str | None = None


def _case_run(
    case: Case, stt: STTBackend, channels: tuple[str, ...], transcribe: Transcribe, base_run: Path
) -> _CaseRun:
    """Run one case on held-out, unless it is n/a here (the backend lacks what it changes, or nothing to
    resample)."""
    cfg = CONFIGS[case.name]
    missing = [cap for cap in requires(cfg) if not getattr(stt, f"supports_{cap}")]
    chans = _case_channels(case, channels)
    note = _case_note(case, chans, channels)
    if missing:
        return _CaseRun(case, None, chans, case.note, f"{stt.name} STT has no {' or '.join(missing)} option")
    if not chans:
        return _CaseRun(case, None, chans, case.note, "no telephony channel in this bench (nothing to resample)")
    if cfg.text_only_change:
        cand_run = transcribe(case.name, channels, BASE_SEED, case.name, base_run)
    else:
        cand_run = transcribe(case.name, chans, BASE_SEED, case.name, None)
    return _CaseRun(case, cand_run, chans, note)


def _case_channels(case: Case, channels: tuple[str, ...]) -> tuple[str, ...]:
    """The bench channels a case runs on: no_resample has no resample step to skip on clean16k."""
    return channels if CONFIGS[case.name].resample_to_16k else tuple(c for c in channels if c != "clean16k")


def _case_note(case: Case, chans: tuple[str, ...], channels: tuple[str, ...]) -> str:
    if chans == channels or not chans:
        return case.note
    return (case.note + "; " if case.note else "") + f"run on {', '.join(chans)} only (no resample step on clean16k)"


def _decide_case(planned: _CaseRun, ctx: _Gating) -> _CaseResult:
    """Decide one case with every gate, with the stability of each decision."""
    case, chans, note = planned.case, planned.chans, planned.note
    if planned.run is None:
        na = dict.fromkeys(GATES, f"n/a: {planned.na}")
        return _CaseResult(_row(case, dict.fromkeys(GATES, None), {}, note), na, {}, {}, {}, {})
    base, cand = ctx.base_score(chans), ctx.score(planned.run)
    block: dict[str, bool | None] = {}
    stable: dict[str, float | None] = {}
    cells: dict[str, str] = {}
    why: dict[str, str] = {}
    deltas: dict[str, dict[str, float]] = {}
    used: dict[str, dict[str, float | None]] = {}
    p_values: dict[str, dict[str, float]] = {}
    family_k: dict[str, int | None] = {}
    for gate in GATES:
        outcome = decide(base, cand, gate)
        block[gate] = {"regression": True, "pass": False}.get(outcome.verdict)
        why[gate] = _why(outcome)
        deltas[gate] = {k: round(v, 6) for k, v in outcome.deltas.items()}
        used[gate] = {k: None if v is None else round(v, 6) for k, v in outcome.thresholds.items()}
        p_values[gate] = {key: float(f"{v:.6g}") for key, v in outcome.p_values.items()}
        family_k[gate] = outcome.k
        stable[gate] = stability(lambda i: ctx.resampled_base(chans, i), cand, gate, outcome.verdict, ctx.draws)
        if outcome.verdict == "no_verdict":
            cells[gate] = "blind" if outcome.blind else "none"
    return _CaseResult(_row(case, block, cells, note, stable), why, deltas, used, p_values, family_k)


def _row(case: Case, block: dict[str, bool | None], cells: dict[str, str], note: str,
         stable: dict[str, float | None] | None = None) -> GateRow:
    """A gate row; stability None for every gate unless given (an n/a row has none)."""
    return GateRow(case.name, case.kind, case.layer, case.construction, block,
                   stable if stable is not None else dict.fromkeys(GATES, None), note, cells)


def _why(outcome: GateOutcome) -> str:
    if outcome.verdict == "no_verdict":
        return f"no verdict: {outcome.reason}"
    parts = [f"blocked on {', '.join(outcome.blocked_on)} at alpha / {outcome.k}" if outcome.blocked_on
             else f"no metric significant at alpha / K, K {outcome.k}"]
    if outcome.untestable:
        parts.append(f"untestable at K {outcome.k}: {', '.join(outcome.untestable)}")
    if outcome.blind:
        parts.append("blind: " + "; ".join(f"{k} ({v})" for k, v in outcome.blind_why.items()))
    return "; ".join(parts)


def _rerun_summary(gate: str, counts: dict[str, int], reruns: int) -> str:
    parts = [f"{counts['regression']}/{reruns} blocked", f"{counts['pass']}/{reruns} pass"]
    if counts["no_verdict"]:
        parts.append(f"{counts['no_verdict']}/{reruns} no verdict")
    return f"{gate} " + ", ".join(parts)


def _run_timing(runs_dir: Path) -> dict[str, dict[str, float]]:
    """Each run's own elapsed seconds and decodes as its run.json records them (for a resumed run, the last
    session's; decodes reused from disk are not counted)."""
    timing = {}
    for path in sorted(runs_dir.glob("*/run.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        timing[path.parent.name] = {"elapsed_s": info.get("elapsed_s", 0.0), "stt_decodes": info.get("stt_decodes", 0)}
    return timing


def _decodes(runs_dir: Path) -> int:
    return sum(json.loads(p.read_text(encoding="utf-8")).get("stt_decodes", 0) for p in runs_dir.glob("*/run.json"))


def _format(data: dict, rows: list[GateRow], why: dict[str, dict[str, str]]) -> str:
    """What `policyear bench` and `policyear table` print. Every listing is in a fixed order (channels as the bench
    ran them, slot types as scored, gates as GATES), so bench.json read back with its keys sorted prints the same."""
    return "\n".join(_header_lines(data) + _slot_lines(data) + _decision_lines(data, rows, why))


def _ordered(mapping: dict, order: Sequence[str]) -> list[tuple[str, Any]]:
    """mapping's items in `order`, then any other keys sorted."""
    return [(k, mapping[k]) for k in order if k in mapping] + sorted(
        (k, v) for k, v in mapping.items() if k not in order)


def _header_lines(data: dict) -> list[str]:
    seeds, rule, clips = data["rerun_seeds"], data["threshold_rule"], data["clip_seconds"]
    voices = sorted(data["render"]["per_voice"].items())
    return [
        data["label"],
        f"entity-weighted WER at weight {data['entity_weight']:g} inside entity spans",
        f"PolicyEar bench: backend {data['backend']} (STT {data['stt_model']}), {data['utts']} utterances "
        f"({data['utts'] // 2} held-out), channels {', '.join(data['channels'])}, {len(seeds['test'])} unchanged "
        f"test reruns on held-out (seeds {_seed_range(seeds['test'])}), "
        + (f"{len(seeds['calibration'])} calibration reruns" if seeds["calibration"] else "no calibration reruns"),
        f"gate rule: {rule['rule']} (paired sign-flip test per metric, units {rule.get('unit', UNIT)}s), block at "
        + (f"p <= alpha / K, K by Tarone (at most M), room from {rule['room']}" if "room" in rule
           else "p <= alpha / M")
        + f", alpha {rule['alpha']}, M " + ", ".join(f"{g} {m}" for g, m in _ordered(rule["m"], GATES)),
        f"slot types scored: {', '.join(data['slot_types_scored'])}",
        f"renders: {data['render']['clips']} clips at rate {', '.join(map(str, data['render']['rates']))}; "
        + "; ".join(f"{v} {c['dev']} dev, {c['heldout']} held-out" for v, c in voices),
        f"clips over 30 s (Whisper's window): {clips['over_30']} of {clips['clips']} "
        f"(over 28 s: {clips['over_28']}; longest {clips['max']:.1f} s)",
        "every number below is on the held-out split",
        "",
    ]


def _slot_lines(data: dict) -> list[str]:
    label, channels, types = data["label"], data["channels"], data["slot_types_scored"]
    base = _ordered(data["silent_errors"]["base"], channels)
    lines = []
    for chan, slots in base:
        n = sum(c["n"] for c in slots.values())
        silent = sum(c["silent"] for c in slots.values())
        lines.append(f"silent errors (base, {chan}): {silent}/{n} slot values wrong but format-valid ({label})")
    lines.append(f"ZIP prefix table (decides which wrong ZIPs are silent): {data['zip_prefix_status']}")
    for chan, slots in _ordered(data["format_joined"], channels):
        lines.append(f"digit groups joined (base, {chan}): " + "; ".join(
            f"{slot} {c['joined']}/{c['n']} ({c['joined_correct']} right{_join_kinds(c['kinds'])})"
            for slot, c in _ordered(slots, DIGIT_TYPES)))
    lines += ["", f"silent-error table (base run; {label})",
              f"{'channel':<12} {'slot':<14} {'n':>4} {'correct':>8} {'silent':>7} {'detectable':>11} {'missing':>8}"]
    for chan, slots in base:
        for slot, c in _ordered(slots, types):
            lines.append(f"{chan:<12} {slot:<14} {c['n']:>4} {c['correct']:>8} {c['silent']:>7} "
                         f"{c['detectable']:>11} {c['missing']:>8}")
    if data["sweep"]:
        lines += ["", "silent-error sweep (held-out; models other than the bench's on the stated sample only)"]
        for model, chans in _ordered(data["sweep"], [data["stt_model"], *SWEEP_SAMPLE]):
            for chan, slots in _ordered(chans, CHANNELS):
                n = sum(c["n"] for c in slots.values())
                joins = data["sweep_joined"][model][chan].values()
                lines.append(f"  {model:<9} {chan:<11} errors {sum(c['errors'] for c in slots.values())}/{n}, "
                             f"silent {sum(c['silent'] for c in slots.values())}/{n}; digit values joined "
                             f"{sum(j['joined'] for j in joins)}/{sum(j['n'] for j in joins)} "
                             f"({sum(j['joined_correct'] for j in joins)} right)")
    return lines


def _decision_lines(data: dict, rows: list[GateRow], why: dict[str, dict[str, str]]) -> list[str]:
    lines = ["", f"gate table ({data['label']})", CELL_LEGEND, format_gate_table(rows), "", STABILITY_NOTE,
             format_stability(rows), "", "why each decision:"]
    for row in rows:
        reasons = why[row.case]
        if len(set(reasons.values())) == 1:
            lines.append(f"  {row.case}: {next(iter(reasons.values()))}")
        else:
            lines += [f"  {row.case} {gate}: {reasons[gate]}" for gate in GATES]
    lines += ["", "unchanged test reruns (held-out, each gate's own test): "
              + "; ".join(_rerun_summary(g, v, data["reruns"]) for g, v in _ordered(data["rerun_verdicts"], GATES)),
              "edge counts (by-construction rows never count; a cell with no decision is undecided):",
              *_edge_lines(dict(_ordered(data["edge"], GATES))),
              f"pre-registered criteria ({CRITERIA_NOTE}):"]
    lines += [f"  {c['status']}: {c['name']} ({c['why']})" for c in data["criteria"]]
    lines += ["", f"elapsed: {data['timing']['elapsed_s']} s, {data['timing']['stt_decodes']} STT decodes"]
    return lines


def _edge_lines(edge: dict[str, dict[str, int]]) -> list[str]:
    return format_edges({g: Edge(**{k: v for k, v in e.items() if k not in ("edge", "ties_pass")})
                         for g, e in edge.items()})


def _join_kinds(kinds: dict[str, int]) -> str:
    """', by comma 2, space 1'; 'space' counts whitespace and a sentence break ('. ') between two numerals alike
    (extract._gap_kind), so the line says so."""
    if not kinds:
        return ""
    return ", by " + ", ".join(f"{'space or sentence break' if k == 'space' else k} {n}" for k, n in kinds.items())


def _seed_range(seeds: list[int]) -> str:
    return f"{seeds[0]} to {seeds[-1]}" if len(seeds) > 1 else str(seeds[0])
