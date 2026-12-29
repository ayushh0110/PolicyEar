"""Runs on the reference engines (`python -m policyear.measure`, or the make targets, on a machine with the
weights). Plain Python, so it runs the same on Windows, macOS and Linux.

--run, the first measurement:

Writes, under --out (default measure/day1):
  bench/        `policyear bench --backend reference --utts 20 --reruns 2 --channels clean16k,g711_loss2` (the
                walking skeleton on the reference engines): bench.json, dataset/ and runs/ with every transcript
  timing/       a 100-utterance dataset rendered once (af_heart, rate 1.0) and decoded through G.711 by each STT
                model in this process, one clip at a time: runs/<model>/ (scoreable run directories)
  timing.json   seconds per clip per model (model load excluded), load times, render time per clip, the machine,
                the installed versions of the reference packages, and the full reference run's budget re-costed
                with these timings
Everything here can be scored again from the transcripts; the .wav files are not needed for that.

python -m policyear.measure --fetch    download the weights once (network; allows downloads in this process only)
python -m policyear.measure --run [--out DIR] [--utts 20] [--timing-clips 100] [--workers 1]   offline
python -m policyear.measure --pack [--out DIR] [--zip FILE]   zip DIR without the .wav files (measure-day1.zip)
python -m policyear.measure --full [--out measure] [--timing measure/day1/timing.json] [--workers 4]   the full
    reference run: bench.json, dataset/ and runs/ under --out; resumable
With none of these, --run. POLICYEAR_DEBUG=1 prints the traceback behind a refusal.

The reference backend module is imported only after the mode is known, because importing it sets HF_HUB_OFFLINE
unless downloads are allowed, and that has to happen before anything imports huggingface_hub.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
import zipfile
from collections.abc import Sequence
from pathlib import Path

from policyear.audio import audio_dir, read_clips, read_wav, write_atomic
from policyear.backends import LABELS, REFERENCE_STT_MODELS, BackendUnavailable, get_backends
from policyear.bench import run_bench, table
from policyear.configs import CONFIGS
from policyear.dataset import dataset_sha256
from policyear.generate import generate_dataset
from policyear.pipeline import clip_seed, decode_options, pipeline_audio
from policyear.render import render_dataset
from policyear.runs import write_run

# The walking skeleton's arguments, on the reference engines.
SKELETON_UTTS, SKELETON_RERUNS, SKELETON_CHANNELS, SKELETON_MODEL = 20, 2, ("clean16k", "g711_loss2"), "base.en"
TIMING_CHANNEL = "g711"
# STT decodes per model in the full reference run, one clip per utterance (200).
#   base.en: 400 base (2 gate channels, both splits) + 200 sweep (clean16k, g711; held-out) + 1,000 test reruns
#   (5 x 100 held-out x 2) + 1,400 STT cases (7 x 100 held-out x 2); no calibration reruns (the gate is the paired
#   sign-flip test at decision time; the first rule, sd-M, had 1,000 more, 5 x 100 dev x 2)
#   tiny.en, small.en: the model-size sample, 100 held-out clips on g711 and g711_snr10
BUDGET_CLIPS = {"tiny.en": 200, "base.en": 3000, "small.en": 200}
RENDER_CLIPS = 200
FULL_UTTS, FULL_RERUNS, FULL_CHANNELS, FULL_MODEL = 200, 5, ("g711_snr10", "g711_loss2"), "base.en"
# Worker processes for --full: 4, the count measured, or fewer on a machine with fewer logical CPUs; each worker is
# capped at cores // workers threads (backends.worker_threads). Measured on a 4-core machine, Dec 25, 16 clips:
# base.en on g711_snr10 0.61 s per clip at 4 workers, 0.67 at 2, 1.35 to 1.51 in
# one process; the Kokoro render 5.7 to 5.8 s per clip at 4 and at 2 workers and 5.0 to 5.7 in one process, so the
# decodes decide it. Not one per logical CPU: an SMT machine would get twice its cores, and every spawned worker loads
# its own engine (peak RSS of one process, measured here Dec 25: Kokoro render 1.8 GB, base.en 0.4 GB, small.en
# 0.85 GB), so 4 render workers need about 7.2 GB of free memory (MEASURE.md).
MEASURED_WORKERS = 4
FULL_WORKERS = min(MEASURED_WORKERS, os.cpu_count() or 1)
# Distributions whose versions go into timing.json: the reference extra is unpinned, so this records what ran.
REFERENCE_PACKAGES = ("torch", "kokoro", "misaki", "faster-whisper", "ctranslate2", "transformers", "huggingface-hub",
                      "numpy", "spacy", "phonemizer-fork", "espeakng-loader")


def run_measure(
    out: Path,
    *,
    backend: str = "reference",
    utts: int = SKELETON_UTTS,
    timing_clips: int = 100,
    models: Sequence[str] = REFERENCE_STT_MODELS,
    workers: int = 1,
) -> dict:
    """The skeleton bench and the timing run; returns timing.json's content. backend other than reference is for
    tests (the fixture runs the same steps in seconds)."""
    out = Path(out)
    if backend == "reference":
        from policyear.backends.reference import missing_requirements

        problems = missing_requirements(models)
        if problems:
            raise BackendUnavailable("the reference engines are not ready:\n  " + "\n  ".join(problems))
    run_bench(backend, out / "bench", utts=utts, reruns=SKELETON_RERUNS, channels=SKELETON_CHANNELS,
              workers=workers, stt_model=SKELETON_MODEL if backend == "reference" else None)
    dataset = generate_dataset(out / "timing" / "dataset", n=timing_clips, seed=0).root
    tts, _ = get_backends(backend)
    started = time.perf_counter()
    render_dataset(dataset, backend, voices=tts.voices[:1], rates=tts.rates[:1], workers=workers)
    render_s = time.perf_counter() - started
    clips = read_clips(dataset, backend)
    timing: dict = {"backend": backend, "label": LABELS[backend], "channel": TIMING_CHANNEL, "clips": {},
                    "s_per_clip": {}, "load_s": {}, "render_s_per_clip": round(render_s / len(clips), 3),
                    "machine": _machine(), "packages": _packages()}
    for model in models:
        load_s, decode_s = _time_model(dataset, backend, model, out / "timing" / "runs" / model)
        timing["clips"][model] = len(clips)
        timing["load_s"][model] = round(load_s, 3)
        timing["s_per_clip"][model] = round(decode_s / len(clips), 4)
    has_all = set(BUDGET_CLIPS) <= set(timing["s_per_clip"])
    timing["budget_h"] = budget_hours(timing["s_per_clip"], timing["render_s_per_clip"]) if has_all else None
    (out / "timing.json").write_text(json.dumps(timing, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                     newline="\n")
    return timing


def _time_model(dataset: Path, backend: str, model: str, run_dir: Path) -> tuple[float, float]:
    """Load one STT model, then decode every clip through the G.711 channel one at a time. Writes a run
    directory and returns (load seconds, decode seconds)."""
    _, stt = get_backends(backend, model)
    cfg = CONFIGS["base"]
    options = decode_options(cfg)
    started = time.perf_counter()
    load = getattr(stt, "load", None)
    if load is not None:
        load()
    load_s = time.perf_counter() - started
    rows, decode_s = [], 0.0
    for clip in read_clips(dataset, backend):
        x, declared = pipeline_audio(read_wav(audio_dir(dataset, backend) / f"{clip.clip_id}.wav"), TIMING_CHANNEL,
                                     clip_seed(0, clip.clip_id, TIMING_CHANNEL), cfg)
        t0 = time.perf_counter()
        text = stt.transcribe(x, declared, options)
        decode_s += time.perf_counter() - t0
        rows.append({"clip_id": clip.clip_id, "utt_id": clip.utt_id, "channel": TIMING_CHANNEL, "text": text})
    info = {"dataset": str(dataset), "dataset_sha256": dataset_sha256(dataset), "backend": backend,
            "label": LABELS[backend], "representative": backend == "reference", "config": "base",
            "channels": [TIMING_CHANNEL], "seed": 0, "stt_model": stt.model, "clips": len(rows),
            "splits": ["dev", "heldout"],
            "stt_decodes": len(rows), "elapsed_s": round(load_s + decode_s, 3)}
    write_run(run_dir, info, rows)
    return load_s, decode_s


def budget_hours(s_per_clip: dict[str, float], render_s_per_clip: float) -> dict[str, float]:
    """Hours of the full reference run at the measured speeds: per STT model, the renders, and the total."""
    hours = {m: round(BUDGET_CLIPS[m] * s_per_clip[m] / 3600, 3) for m in BUDGET_CLIPS}
    hours["render"] = round(RENDER_CLIPS * render_s_per_clip / 3600, 3)
    return {**hours, "total": round(sum(hours.values()), 3)}


def run_full(
    out: Path, timing_path: Path, *, backend: str = "reference", utts: int = FULL_UTTS, reruns: int = FULL_RERUNS,
    workers: int = 1,
) -> dict:
    """The full reference run: the full bench on base.en over the gate channels with the silent-error sweep, into
    `out` (bench.json there is what the README's numbers are checked against), with the timing
    run's speeds and the budget they give added to bench.json's timing. Resumes when run again with the same out.
    backend other than reference is for tests."""
    timing = json.loads(Path(timing_path).read_text(encoding="utf-8"))
    if backend == "reference":
        from policyear.backends.reference import missing_requirements

        problems = missing_requirements(REFERENCE_STT_MODELS)
        if problems:
            raise BackendUnavailable("the reference engines are not ready:\n  " + "\n  ".join(problems))
    report = run_bench(backend, out, utts=utts, reruns=reruns, channels=FULL_CHANNELS, workers=workers,
                       stt_model=FULL_MODEL if backend == "reference" else None, sweep=backend == "reference")
    data = dict(report.data)
    # The budget is recomputed for this plan from the timing run's speeds, never copied: a timing.json from an
    # earlier plan holds that plan's budget.
    has_all = set(BUDGET_CLIPS) <= set(timing["s_per_clip"])
    budget = budget_hours(timing["s_per_clip"], timing["render_s_per_clip"]) if has_all else None
    data["timing"] = {**data["timing"], "s_per_clip": timing["s_per_clip"], "clips": timing["clips"],
                      "render_s_per_clip": timing["render_s_per_clip"], "budget_h": budget,
                      "timing_file": str(timing_path)}
    write_atomic(Path(out) / "bench.json", json.dumps(data, indent=1, sort_keys=True) + "\n")
    return data


def _machine() -> dict[str, str | int | None]:
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "cpu_threads_env": os.environ.get("POLICYEAR_CPU_THREADS")}


def _packages() -> dict[str, str | None]:
    """Installed version of each reference package, None when it is not installed."""
    found: dict[str, str | None] = {}
    for name in REFERENCE_PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def pack(out: Path, archive: Path | None = None) -> tuple[Path, int]:
    """Zip `out` without its .wav files, entries under measure/<out's name>/ with forward slashes (the zip
    module, so no tar is needed on Windows). Returns the archive and the number of files in it."""
    out = Path(out)
    if not out.is_dir():
        raise FileNotFoundError(f"{out} is not a folder; run `python -m policyear.measure --run` first")
    archive = Path(archive) if archive is not None else Path(f"measure-{out.name}.zip")
    root = Path("measure") / out.name
    files = [p for p in sorted(out.rglob("*")) if p.is_file() and p.suffix.lower() != ".wav"]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, (root / path.relative_to(out)).as_posix())
    return archive, len(files)


def _fetch() -> list[str]:
    os.environ["POLICYEAR_ALLOW_DOWNLOAD"] = "1"  # this process only, set before the reference module is imported
    from policyear.backends.reference import fetch

    return fetch()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m policyear.measure", description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="download the reference weights and spaCy model (network)")
    mode.add_argument("--run", action="store_true", help="the skeleton bench and the timing run, offline (default)")
    mode.add_argument("--pack", action="store_true", help="zip --out without the .wav files, to send back")
    mode.add_argument("--full", action="store_true",
                      help="the full reference run (about 1 h on 4 cores with 4 workers; resumes), into --out")
    parser.add_argument("--out", type=Path, help="default measure/day1 (--run, --pack) or measure (--full)")
    parser.add_argument("--timing", type=Path, default=Path("measure/day1/timing.json"),
                        help="--full: the timing run whose speeds go into bench.json")
    parser.add_argument("--zip", type=Path, help="archive for --pack (default measure-<out name>.zip)")
    parser.add_argument("--utts", type=int, default=SKELETON_UTTS)
    parser.add_argument("--timing-clips", type=int, default=100)
    parser.add_argument("--workers", type=int,
                        help="worker processes; default 1 (--run: the timing run is one process) or "
                             "min(4, logical CPUs) (--full; about 1.8 GB of memory each while rendering)")
    args = parser.parse_args(argv)
    if args.workers is None:
        args.workers = FULL_WORKERS if args.full else 1
    if args.out is None:
        args.out = Path("measure") if args.full else Path("measure/day1")
    try:
        if args.fetch:
            for line in _fetch():
                print(line)
            return 0
        if args.pack:
            archive, count = pack(args.out, args.zip)
            print(f"wrote {archive} ({count} files, {archive.stat().st_size / 1e6:.1f} MB): send this file back")
            return 0
        if args.full:
            data = run_full(args.out, args.timing, workers=args.workers)
            print(table(args.out))
            print(f"wrote {args.out / 'bench.json'}: {len(data['gate_table'])} gate rows, "
                  f"{data['timing']['stt_decodes']} STT decodes in {data['timing']['elapsed_s']} s")
            return 0
        timing = run_measure(args.out, utts=args.utts, timing_clips=args.timing_clips, workers=args.workers)
    except (BackendUnavailable, FileNotFoundError) as exc:
        if os.environ.get("POLICYEAR_DEBUG"):
            traceback.print_exc()
        print(f"policyear measure: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(timing, indent=1, sort_keys=True))
    print(f"wrote {args.out}: pack it with `python -m policyear.measure --pack` (leaves the .wav files out)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
