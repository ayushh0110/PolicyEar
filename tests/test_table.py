"""`policyear table`: the bench's own tables from bench.json, and the entity gate decided again at another weight."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policyear.bench import run_bench, table


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory):
    return run_bench("fixture", tmp_path_factory.mktemp("b") / "bench", utts=40, reruns=2, channels=("g711_loss2",))


def test_table_prints_what_the_bench_printed(bench):
    assert table(bench.out) == bench.text
    assert table(bench.out, 3.0) == bench.text, "the bench's own weight: nothing is rescored"


def test_another_entity_weight_rescores_only_the_entity_gate_and_leaves_bench_json(bench):
    before = (bench.out / "bench.json").read_bytes()
    text = table(bench.out, 10.0)
    assert "entity-weighted WER at weight 10 inside entity spans" in text
    assert (bench.out / "bench.json").read_bytes() == before
    from policyear.bench import _decide_case, _decisions, _Gating, _rerun_case
    from policyear.configs import CASES

    data = json.loads(before)
    runs = bench.out / "runs"
    seeds = data["rerun_seeds"]
    ctx = _Gating(bench.out / "dataset", runs / "base", [runs / f"test-{s}" for s in seeds["test"]], 10.0)
    results = [_decide_case(_rerun_case(c, r, runs), ctx) for c, r in zip(CASES, data["gate_table"], strict=True)]
    again = _decisions(ctx, results, tuple(data["channels"]), "fixture", 40, 2, None, data["stt_model"])
    moved = False
    for old, new in zip(data["gate_table"], again["gate_table"], strict=True):
        for gate in ("policyear", "wer", "cer"):
            assert old["block"][gate] == new["block"][gate]
            assert old["deltas"].get(gate) == new["deltas"].get(gate)
            assert old["p_values"].get(gate) == new["p_values"].get(gate)
        moved |= old["deltas"].get("entity", {}).get("ew_wer") != new["deltas"].get("entity", {}).get("ew_wer")
    assert moved, "the weight reached the entity-weighted cost"


def test_a_weight_that_is_not_positive_is_refused(bench):
    with pytest.raises(ValueError, match="positive"):
        table(bench.out, 0.0)


def test_the_sweep_carries_join_counts_per_cell_and_the_timing_lists_every_run(tmp_path: Path):
    report = run_bench("fixture", tmp_path / "sweep", utts=20, reruns=1, channels=("g711_loss2",), sweep=True)
    data = report.data
    assert {m: set(c) for m, c in data["sweep_joined"].items()} == {m: set(c) for m, c in data["sweep"].items()}
    for model, chans in data["sweep_joined"].items():
        for chan, slots in chans.items():
            assert set(slots) <= {"zip", "policy_number", "vin", "mbi"}, (model, chan)
            for slot, j in slots.items():
                assert j["n"] == data["sweep"][model][chan][slot]["n"], (model, chan, slot)
    runs = {p.name for p in (report.out / "runs").iterdir() if (p / "run.json").is_file()}
    assert set(data["timing"]["runs"]) == runs and data["timing"]["render_s"] >= 0
    assert "digit values joined" in report.text and table(report.out) == report.text
