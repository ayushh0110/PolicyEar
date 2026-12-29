"""`policyear rescore`: every run on disk scored again with this code, into bench.json; and the numbers it adds for
the write-up (error causes, the end-of-turn construction check, the slot error counts behind each gate row)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from policyear.attribution import collapsed_double, reading_runs, value_in_transcript
from policyear.bench import code_version, rescore, run_bench
from policyear.construction import cut_outcome, segment_ends
from policyear.dataset import Segment
from policyear.report import GateRow, edge_counts
from policyear.thresholds import RULE

SCORED_KEYS = ("gate_table", "edge", "rerun_verdicts", "rerun_blocks", "criteria", "threshold_rule", "rerun_seeds",
               "silent_errors", "format_joined", "sweep", "slot_errors", "error_causes")


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory):
    return run_bench("fixture", tmp_path_factory.mktemp("r") / "bench", utts=40, reruns=2, channels=("g711_loss2",))


def test_rescoring_unchanged_code_reproduces_the_bench_and_keeps_what_was_measured(bench, tmp_path: Path):
    before = (bench.out / "bench.json").read_bytes()
    report = rescore(bench.out, tmp_path / "again.json")
    assert (bench.out / "bench.json").read_bytes() == before, "--out leaves the bench's own bench.json alone"
    again = json.loads((tmp_path / "again.json").read_text())
    for key in SCORED_KEYS:
        assert again[key] == bench.data[key], key
    assert again["timing"] == bench.data["timing"] and again["render"] == bench.data["render"]
    assert report.text == bench.text
    assert again["provenance"]["decoded_by"] == bench.data["provenance"]["decoded_by"]
    assert again["provenance"]["scored_by"]["src_sha256"] == code_version()["src_sha256"]


def test_rescore_records_the_decoding_commit_only_when_bench_json_lacks_one(bench, tmp_path: Path):
    old = json.loads((bench.out / "bench.json").read_text())
    del old["provenance"]
    copy = tmp_path / "bench"
    copy.mkdir()
    (copy / "bench.json").write_text(json.dumps(old))
    for name in ("dataset", "runs"):
        (copy / name).symlink_to(bench.out / name)
    rescore(copy, decoded_by="abc1234")
    assert json.loads((copy / "bench.json").read_text())["provenance"]["decoded_by"]["commit"] == "abc1234"


def test_a_bench_that_ran_calibration_reruns_is_rescored_without_them(bench, tmp_path: Path):
    """A bench.json from the sd-M rule lists calibration seeds; the gate needs none, so the rescore reads only the
    base, the test reruns and the cases, and gives what a bench run now gives."""
    old = json.loads((bench.out / "bench.json").read_text())
    old["rerun_seeds"] = {"calibration": [1, 2], "test": old["rerun_seeds"]["test"]}
    old["threshold_rule"] = {"rule": "sd-M", "alpha": 0.05, "m": old["threshold_rule"]["m"]}
    copy = tmp_path / "bench"
    copy.mkdir()
    (copy / "bench.json").write_text(json.dumps(old))
    for name in ("dataset", "runs"):
        (copy / name).symlink_to(bench.out / name)
    again = rescore(copy, tmp_path / "again.json").data
    for key in SCORED_KEYS:
        assert again[key] == bench.data[key], key
    assert again["rerun_seeds"]["calibration"] == [] and again["threshold_rule"]["rule"] == RULE


def test_slot_error_counts_are_the_scores_of_the_runs_on_disk(bench):
    from policyear.score import score_run

    errors, chans = bench.data["slot_errors"], tuple(bench.data["channels"])
    runs, dataset = bench.out / "runs", bench.out / "dataset"
    base = score_run(dataset, runs / "base", "heldout", chans)
    cand = score_run(dataset, runs / "zip_int_cast", "heldout", chans)
    cell = errors["cases"]["zip_int_cast"]
    assert cell["candidate"] == {t: c.errors for t, c in cand.slots.items()}
    assert cell["base"] == {t: c.errors for t, c in base.slots.items()} == {
        t: v["errors"] for t, v in errors["base"].items()}
    assert cell["candidate"]["zip"] > cell["base"]["zip"], "the cast drops leading zeros"
    assert errors["test_reruns"] == {
        f"test-{s}": score_run(dataset, runs / f"test-{s}", "heldout", chans).silent_total.errors
        for s in bench.data["rerun_seeds"]["test"]}


def test_the_simple_reading_spells_out_ids_without_the_extractor():
    assert reading_runs("Vin is two Tango 1, five Tango Bravo X-ray Lima 6, and ugh") == ["2T15TBXL6"]
    assert reading_runs("the number is C as in Cat 4F, as in Frank, double 3") == ["C4F33"]
    assert value_in_transcript("zip", "06632", "I'm at oh six six three two today")
    assert not value_in_transcript("zip", "06632", "I'm at six six three two today")
    assert value_in_transcript("dob", "1958-03-03", "born 03-03-1958")
    assert value_in_transcript("dob", "1958-03-03", "born 3/3/1958")
    assert value_in_transcript("amount", "2108.35", "I owe $2,108.35")
    assert value_in_transcript("carrier", "Pell River Casualty", "it's pell river casualty, yes")
    assert value_in_transcript("policy_number", "KO1234", "K O one two three four"), "O reads as 0 on both sides"


def test_a_collapsed_double_is_one_character_of_a_pair_dropped():
    assert collapsed_double("1W80G81YV05", None) is False
    assert collapsed_double("TC14143222", "TC1414322")
    assert not collapsed_double("TC14143222", "TC1414322X")
    assert not collapsed_double("123456", "12345"), "no doubled pair in the truth"


def test_ties_are_split_into_both_block_and_both_pass():
    def row(case: str, pe: bool, base: bool) -> GateRow:
        block: dict[str, bool | None] = {"policyear": pe, "wer": base, "cer": base, "entity": base}
        return GateRow(case, "regression", "audio", "measured", block, dict.fromkeys(block, None))

    edge = edge_counts([row("a", True, True), row("b", False, False), row("c", False, False)])["wer"]
    assert (edge.ties, edge.ties_block) == (3, 1)
    assert edge.as_dict()["ties_pass"] == 2


def _speechy(seconds: float, rng: np.random.Generator) -> np.ndarray:
    return (0.3 * rng.standard_normal(int(16000 * seconds))).astype(np.float32)


def test_the_cut_check_finds_segments_from_the_renderers_silences_and_names_what_is_lost():
    rng = np.random.default_rng(0)
    segments = (Segment("opener", "hi", 300), Segment("slot", "one two", 300), Segment("closer", "bye", 0))
    pad = np.zeros(4800, dtype=np.float32)
    parts = [pad, _speechy(0.5, rng), np.zeros(4800, np.float32), _speechy(0.8, rng), np.zeros(4800, np.float32),
             _speechy(0.4, rng), pad]
    audio = np.concatenate(parts)
    ends = segment_ends(audio, segments)
    assert ends == pytest.approx([0.8, 1.9, 2.6])
    assert cut_outcome(audio, segments, "clean16k", 0, "c", 1200) == ("uncut", 0)
    assert cut_outcome(audio, segments, "clean16k", 0, "c", 250) == ("slots_lost", 1)
    long_pause = (Segment("slot", "one two", 900), Segment("closer", "bye", 0))
    audio = np.concatenate([pad, _speechy(0.8, rng), np.zeros(14400, np.float32), _speechy(0.4, rng), pad])
    assert cut_outcome(audio, long_pause, "clean16k", 0, "c", 600) == ("slot_free_only", 0)
    with pytest.raises(ValueError, match="renderer's layout"):
        segment_ends(audio, segments)
