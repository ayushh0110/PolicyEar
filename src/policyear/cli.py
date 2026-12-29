"""policyear: score speech-to-text on insurance slot values and gate a pipeline change on them."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from policyear.backends import BACKENDS, BackendUnavailable
from policyear.channel import CHANNELS

SPLIT_CHOICES = {"dev": ("dev",), "heldout": ("heldout",), "all": ("dev", "heldout")}


def _channels(value: str) -> tuple[str, ...]:
    names = tuple(v.strip() for v in value.split(",") if v.strip())
    unknown = [n for n in names if n not in CHANNELS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"channels must be a comma list of {', '.join(CHANNELS)}")
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="policyear", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic dataset")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--n", type=int, default=200)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--templates", type=Path)
    gen.add_argument("--expect-sha256")

    ren = sub.add_parser("render", help="render a dataset's utterances to 16 kHz clips")
    ren.add_argument("--dataset", type=Path, required=True)
    ren.add_argument("--backend", choices=BACKENDS, required=True)
    ren.add_argument("--voices", type=lambda v: tuple(v.split(",")))
    ren.add_argument("--rates", type=lambda v: tuple(float(r) for r in v.split(",")))
    ren.add_argument("--utts", type=int)
    ren.add_argument("--workers", type=int, default=1)
    ren.add_argument("--alternate-voices", action="store_true",
                     help="one clip per utterance and rate, the voices taking turns within each split")

    tra = sub.add_parser("transcribe", help="run one pipeline config over the clips")
    tra.add_argument("--dataset", type=Path, required=True)
    tra.add_argument("--backend", choices=BACKENDS, required=True)
    tra.add_argument("--config", required=True)
    tra.add_argument("--channels", type=_channels, required=True)
    tra.add_argument("--seed", type=int, default=0)
    tra.add_argument("--stt-model")
    tra.add_argument("--from-run", type=Path, help="base run whose STT output a text-only config reuses")
    tra.add_argument("--split", choices=tuple(SPLIT_CHOICES), default="all",
                     help="transcribe only the utterances of this split (default all)")
    tra.add_argument("--out", type=Path, required=True)
    tra.add_argument("--workers", type=int, default=1)

    sco = sub.add_parser("score", help="slot outcomes and normalised WER of one run")
    sco.add_argument("--run", type=Path, required=True)
    sco.add_argument("--dataset", type=Path)
    sco.add_argument("--split", choices=("heldout", "dev", "all"), default="heldout")

    ben = sub.add_parser("bench", help="the whole benchmark in one command")
    ben.add_argument("--backend", choices=BACKENDS, required=True)
    ben.add_argument("--utts", type=int, default=200)
    ben.add_argument("--reruns", type=int, default=5)
    ben.add_argument("--channels", type=_channels, default=("g711_snr10", "g711_loss2"))
    ben.add_argument("--seed", type=int, default=0)
    ben.add_argument("--stt-model")
    ben.add_argument("--workers", type=int, default=1)
    ben.add_argument("--templates", type=Path)
    ben.add_argument("--expect-sha256")
    ben.add_argument("--out", type=Path, required=True)

    from policyear.gate import add_arguments as add_gate_arguments

    gat = sub.add_parser("gate", help="base run vs candidate run: exit 0 pass, 1 regression, 2 no verdict")
    add_gate_arguments(gat)

    res = sub.add_parser("rescore", help="score every run of a bench again with this code and write bench.json")
    res.add_argument("--bench", type=Path, required=True, help="a bench --out directory (holds bench.json and runs/)")
    res.add_argument("--out", type=Path, help="where to write the new bench.json (default: the bench's own)")
    res.add_argument("--decoded-by", help="the commit that decoded the runs, when bench.json does not record it")
    res.add_argument("--check", action="store_true",
                     help="exit 1 unless the rescore equals the stored bench.json (provenance aside); needs --out")

    chk = sub.add_parser("check-readme", help="every number in the README against bench.json: exit 0 or 1")
    chk.add_argument("--readme", type=Path, default=Path("README.md"))
    chk.add_argument("--bench", type=Path, default=Path("measure/bench.json"))
    chk.add_argument("--timing", type=Path, default=Path("measure/day1/timing.json"))
    chk.add_argument("--sealed", type=Path, default=Path("measure-sealed/bench.json"),
                     help="the sealed run's bench.json; its numbers are checked when the file exists")
    chk.add_argument("--print-tables", action="store_true", help="print the README's tables as the bench renders them")

    tab = sub.add_parser("table", help="print a bench's tables; --entity-weight decides the gates again at that weight")
    tab.add_argument("--bench", type=Path, required=True, help="a bench --out directory (holds bench.json)")
    tab.add_argument("--entity-weight", type=float,
                     help="weight inside entity spans (default: the bench's own, 3); rescored from the runs on disk")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (BackendUnavailable, FileExistsError, FileNotFoundError, ValueError) as exc:
        # The refusals the code raises on purpose (SealedMismatch is a ValueError whose message names the sha256
        # that did not match). A programming error can also be a ValueError: POLICYEAR_DEBUG=1 shows its traceback.
        if os.environ.get("POLICYEAR_DEBUG"):
            traceback.print_exc()
        print(f"policyear {args.command}: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.command == "generate":
        from policyear.generate import generate_dataset

        manifest = generate_dataset(args.out, args.n, args.seed, args.templates, args.expect_sha256)
        print(f"wrote {args.n} utterances to {manifest.root}")
    elif args.command == "render":
        from policyear.render import render_dataset

        out = render_dataset(args.dataset, args.backend, args.voices, args.rates, args.utts, args.workers,
                             alternate_voices=args.alternate_voices)
        print(f"wrote clips to {out}")
    elif args.command == "transcribe":
        from policyear.pipeline import transcribe_dataset

        run = transcribe_dataset(args.dataset, args.backend, args.config, args.channels, args.seed, args.out,
                                 args.stt_model, args.workers, args.from_run, splits=SPLIT_CHOICES[args.split])
        print(f"wrote run to {run}")
    elif args.command == "score":
        from policyear.runs import read_run
        from policyear.score import score_run

        info, _ = read_run(args.run)
        score = score_run(args.dataset or info.dataset, args.run, args.split)
        print(info.label)
        print(json.dumps({"split": score.split, "clips": score.clips, "baselines": score.baselines,
                          "slots": {t: c.as_dict() for t, c in score.slots.items()}}, indent=1))
    elif args.command == "gate":
        from policyear.gate import run_gate

        return run_gate(args)
    elif args.command == "bench":
        from policyear.bench import run_bench

        report = run_bench(args.backend, args.out, args.utts, args.reruns, args.channels, args.seed, args.workers,
                           args.stt_model, templates=args.templates, expect_sha256=args.expect_sha256)
        print(report.text)
    elif args.command == "rescore":
        from policyear.bench import rescore

        if args.check and args.out is None:
            raise ValueError("--check compares against the stored bench.json, so it needs --out elsewhere")
        stored = json.loads((args.bench / "bench.json").read_text(encoding="utf-8")) if args.check else None
        report = rescore(args.bench, args.out, args.decoded_by)
        print(report.text)
        if stored is not None:
            from policyear.bench import bench_differences

            differences = bench_differences(stored, report.data)
            for line in differences:
                print(f"rescore differs: {line}", file=sys.stderr)
            print(f"rescore matches {args.bench / 'bench.json'}" if not differences
                  else f"rescore: {len(differences)} keys differ from {args.bench / 'bench.json'}")
            return 1 if differences else 0
    elif args.command == "check-readme":
        from policyear.readme_check import main as check_readme

        sealed = args.sealed if args.sealed is not None and args.sealed.is_file() else None
        return check_readme(args.readme, args.bench, args.timing, args.print_tables, sealed)
    elif args.command == "table":
        from policyear.bench import table

        print(table(args.bench, args.entity_weight))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
