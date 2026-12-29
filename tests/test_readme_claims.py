"""The README claim checker (make check-readme): every number in README.md against measure/bench.json and the sealed
runs' bench.json files."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest

from policyear.configs import CASES
from policyear.readme_check import SEALED_V2_TABLES, TABLES, Claim, Facts, check, numbers_in_prose, sealed_v2_beside
from policyear.readme_claims import CLAIMS, SEALED_CLAIMS, SEALED_V2_CLAIMS

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
BENCH = ROOT / "measure" / "bench.json"
TIMING = ROOT / "measure" / "day1" / "timing.json"
SEALED = ROOT / "measure-sealed" / "bench.json"
SEALED_V2 = ROOT / "measure-sealed-v2" / "bench.json"
ALL = (*CLAIMS, *(SEALED_CLAIMS if SEALED.is_file() else ()), *(SEALED_V2_CLAIMS if SEALED_V2.is_file() else ()))
BOTH_SEALED = SEALED.is_file() and SEALED_V2.is_file()
pytestmark = pytest.mark.skipif(not (BENCH.is_file() and TIMING.is_file()), reason="measure/ not shipped here")


@pytest.fixture(scope="module")
def facts() -> Facts:
    return Facts.load(BENCH, TIMING, SEALED if SEALED.is_file() else None, SEALED_V2 if SEALED_V2.is_file() else None)


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


def test_the_readme_holds_against_the_bench(readme: str, facts: Facts):
    assert check(readme, facts, ALL) == []


def test_a_changed_prose_number_fails(readme: str, facts: Facts):
    changed = re.sub(r"base\.en got 129(\s+)of 428", r"base.en got 130\1of 428", readme, count=1)
    assert changed != readme
    problems = check(changed, facts, ALL)
    assert any("claim occurs 0 times" in p and "129 of 428" in p for p in problems)
    assert any("number '130' is in no claim" in p for p in problems)


def test_a_number_no_claim_covers_fails(readme: str, facts: Facts):
    for added in ("We also ran 7 more cases.", "We also ran seven more cases."):
        problems = check(readme.replace("## Limitations", f"{added}\n\n## Limitations", 1), facts, ALL)
        assert len(problems) == 1 and "is in no claim" in problems[0], added


def test_numbers_in_code_are_left_to_the_code(readme: str, facts: Facts):
    assert check(readme.replace("## Limitations", "Run `make test-7`.\n\n## Limitations", 1), facts, ALL) == []


def test_a_changed_table_cell_fails(readme: str, facts: Facts):
    changed = readme.replace("| `lowpass_2500` | 18/20 |", "| `lowpass_2500` | 19/20 |", 1)
    assert changed != readme
    assert check(changed, facts, ALL) == ["table stability: differs from the bench (policyear check-readme "
                                             "--print-tables)"]


def test_a_changed_bench_fails_the_numbers_that_came_from_it(readme: str, facts: Facts):
    bench = copy.deepcopy(facts.bench)
    bench["silent_errors"]["base"]["g711_snr10"]["vin"]["silent"] += 1
    problems = check(readme, Facts(bench, facts.timing, facts.manifest, facts.sealed, facts.sealed_v2), ALL)
    assert any("Silent errors are rare" in p for p in problems)
    assert any(p.startswith("table by_type") for p in problems)


def test_a_sentence_whose_facts_changed_fails_even_with_the_same_numbers(readme: str, facts: Facts):
    bench = copy.deepcopy(facts.bench)
    row = next(r for r in bench["gate_table"] if r["case"] == "no_vocab_prompt")
    row["block"]["policyear"] = True
    problems = check(readme, Facts(bench, facts.timing, facts.manifest, facts.sealed, facts.sealed_v2), ALL)
    assert any("carrier got worse" in p and "the bench says otherwise" in p for p in problems)
    assert any("entity-span baseline" in p and "the bench says otherwise" in p for p in problems)


@pytest.mark.parametrize(("old", "new"), [
    ("so PolicyEar has no edge over it", "so PolicyEar has an edge over it"),
    ("none of the new wrong values were silent", "all of the new wrong values were silent"),
    ("PolicyEar and entity none.", "PolicyEar and entity twice."),
    ("over CER, the two text bugs", "over CER, the three text bugs"),
    ("blocks the other, `no_vocab_prompt`, which PolicyEar passes", "blocks the other, `beam_narrow`, which PolicyEar "
                                                                     "passes"),
    ("a doubled digit or letter that came out single", "a dropped letter"),
    *([("The entity gate blocked both", "The entity gate passed both"),
       ("then false-blocked 4 of 5 on the first sealed set", "then passed 4 of 5 on the first sealed set")]
      if SEALED.is_file() else []),
    *([("so on unseen wording PolicyEar is not the stronger regression gate",
        "so on unseen wording PolicyEar is the stronger regression gate"),
       ("passed every gate.", "passed no gate."),
       ("and none of the metrics it could test reached", "and two of the metrics it could test reached"),
       ("the same two text bugs, which I planted", "the same three text bugs, which I planted")]
      if BOTH_SEALED else []),
])
def test_a_changed_wording_fails(readme: str, facts: Facts, old: str, new: str):
    """Wording changes that passed while the checker bound only numbers."""
    pattern = r"\s+".join(map(re.escape, old.split()))
    changed, count = re.subn(pattern, new, readme)
    assert count == 1, old
    problems = check(changed, facts, ALL)
    assert problems and not any(p.startswith("table ") for p in problems), problems


@pytest.mark.skipif(not SEALED.is_file(), reason="measure-sealed/bench.json not shipped here")
def test_sealed_numbers_need_the_sealed_bench(readme: str, facts: Facts):
    without_v1 = tuple(c for c in ALL if c not in SEALED_CLAIMS)
    problems = check(readme, Facts(facts.bench, facts.timing, facts.manifest, None, facts.sealed_v2), without_v1)
    tables = [p for p in problems if p.startswith("table ")]
    assert sorted(tables) == ["table sealed: needs the sealed run's bench.json (--sealed)",
                              "table sealed_gate: needs the sealed run's bench.json (--sealed)",
                              *(["table sealed_v2: the bench does not hold what it needs (KeyError: 'the v1 sealed "
                                 "bench (--sealed), for the v1 column')"] if SEALED_V2.is_file() else [])]
    assert any("is in no claim" in p for p in problems)


@pytest.mark.skipif(not SEALED_V2.is_file(), reason="measure-sealed-v2/bench.json not shipped here")
def test_v2_numbers_need_the_v2_bench(readme: str, facts: Facts):
    without_v2 = tuple(c for c in ALL if c not in SEALED_V2_CLAIMS)
    problems = check(readme, Facts(facts.bench, facts.timing, facts.manifest, facts.sealed), without_v2)
    tables = [p for p in problems if p.startswith("table ")]
    assert sorted(tables) == sorted(f"table {name}: needs the v2 sealed run's bench.json (measure-sealed-v2)"
                                    for name in SEALED_V2_TABLES)
    assert any("is in no claim" in p and "4 of 7" in p for p in problems)


@pytest.mark.skipif(not BOTH_SEALED, reason="the sealed benches are not shipped here")
def test_a_changed_v2_bench_fails(readme: str, facts: Facts):
    assert facts.sealed_v2 is not None
    v2 = copy.deepcopy(facts.sealed_v2.bench)
    row = next(r for r in v2["gate_table"] if r["case"] == "lowpass_2500")
    row["block"]["policyear"] = True
    held = Facts(v2, facts.timing, {})
    problems = check(readme, Facts(facts.bench, facts.timing, facts.manifest, facts.sealed, held), ALL)
    assert any("On it PolicyEar blocked" in p for p in problems)
    assert any("PolicyEar missed `lowpass_2500`" in p and "the bench says otherwise" in p for p in problems)
    assert any(p.startswith("table sealed_v2_summary:") for p in problems)
    assert any(p.startswith("table sealed_v2_gate:") for p in problems)


@pytest.mark.skipif(not BOTH_SEALED, reason="the sealed benches are not shipped here")
def test_the_v2_bench_must_come_from_the_frozen_code(readme: str, facts: Facts):
    assert facts.sealed_v2 is not None
    v2 = copy.deepcopy(facts.sealed_v2.bench)
    v2["provenance"]["scored_by"]["src_dirty"] = True
    problems = check(readme, Facts(facts.bench, facts.timing, facts.manifest, facts.sealed, Facts(v2, {}, {})), ALL)
    assert any("from commit" in p and "the bench says otherwise" in p for p in problems)


def test_the_v2_bench_is_found_beside_measure():
    assert sealed_v2_beside(BENCH) == (SEALED_V2.resolve() if SEALED_V2.is_file() else None)


@pytest.mark.skipif(not SEALED.is_file(), reason="measure-sealed/bench.json not shipped here")
def test_a_changed_sealed_bench_fails(readme: str, facts: Facts):
    assert facts.sealed is not None
    sealed = copy.deepcopy(facts.sealed.bench)
    sealed["rerun_verdicts"]["policyear"]["regression"] -= 1
    sealed["rerun_verdicts"]["policyear"]["pass"] += 1
    held = Facts(sealed, facts.timing, {})
    problems = check(readme, Facts(facts.bench, facts.timing, facts.manifest, held, facts.sealed_v2), ALL)
    assert any("unchanged test reruns there" in p for p in problems)
    assert any(p.startswith("table sealed:") for p in problems)


def test_a_claim_may_not_hold_a_literal_number(readme: str, facts: Facts):
    bad = (*ALL, Claim("base.en got {} of 428 slot values wrong", lambda f: [129]))
    assert any("holds a number outside its placeholders" in p for p in check(readme, facts, bad))


def test_every_table_is_in_the_readme_once(readme: str):
    for name in (*TABLES, *(SEALED_V2_TABLES if SEALED_V2.is_file() else ())):
        assert readme.count(f"<!-- table: {name} -->") == 1, name


def test_the_numbers_the_checker_reads():
    assert numbers_in_prose("on 4 CPUs, 1,200 ms, 1.55x, 0.0402 and two gates; G.711, g711_snr10, `make test-7`") == [
        "4", "1,200", "1.55", "0.0402", "two"]
    assert numbers_in_prose("it lost once, none passed, one row; someone, phone, a leading zero") == [
        "once", "none", "one"]


def test_the_case_note_agrees_with_the_construction_check(facts: Facts):
    note = next(c.note for c in CASES if c.name == "vad_end_timeout_short")
    lost, total = map(int, re.search(r"(\d+)/(\d+) held-out clips", note).groups())  # type: ignore[union-attr]
    cell = facts.vad("vad_end_timeout_short", "g711_snr10", "heldout")
    assert (lost, total) == (cell["slots_lost"], sum(cell[k] for k in ("uncut", "slot_free_only", "slots_lost")))


def test_a_type_error_in_a_claim_is_a_bug_under_the_current_rule():
    """A TypeError while filling a claim is reported as 'cannot be filled' only for a bench
    written under another gate rule (which can hold None where a filler expects a mapping); under the current rule
    it is raised, so a bug in a filler is not hidden. A missing key is reported under either rule."""
    from policyear.thresholds import RULE

    broken = Claim("we ran {} cases", lambda f: [f.bench["threshold_rule"]["m"]["policyear"] + "x"])
    missing = Claim("we ran {} cases", lambda f: [f.bench["no such key"]])
    current = Facts({"threshold_rule": {"rule": RULE, "m": {"policyear": 9}}}, {}, {})
    other = Facts({"threshold_rule": {"rule": "sd-M", "m": {"policyear": 9}}}, {}, {})
    with pytest.raises(TypeError):
        check("", current, [broken])
    assert any("cannot be filled" in p and "TypeError" in p for p in check("", other, [broken]))
    for facts in (current, other):
        assert any("cannot be filled" in p and "KeyError" in p for p in check("", facts, [missing]))
