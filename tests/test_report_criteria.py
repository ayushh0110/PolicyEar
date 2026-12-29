"""The pre-registered criteria from real cells: settled only when the decided cells settle them either way."""

from __future__ import annotations

from policyear.configs import CASES
from policyear.report import CRITERIA, GateRow, criteria_from_cells, criteria_from_sweep, rerun_criteria

GATES = ("policyear", "wer", "cer", "entity")


def _rows(overrides: dict[str, dict[str, bool | None]]) -> list[GateRow]:
    """Every case: regressions blocked by every gate, look-alikes passed by every gate, unless overridden."""
    rows = []
    for case in CASES:
        block: dict[str, bool | None] = dict.fromkeys(GATES, case.kind == "regression")
        block.update(overrides.get(case.name, {}))
        rows.append(GateRow(case.name, case.kind, case.layer, case.construction, block, dict.fromkeys(GATES, None)))
    return rows


def _status(rows: list[GateRow]) -> dict[str, str]:
    return {name: status for name, (status, _) in criteria_from_cells(rows).items()}


def test_every_criterion_is_decided_by_exactly_one_source():
    cells = set(criteria_from_cells(_rows({})))
    reruns = set(rerun_criteria({"regression": 0, "pass": 5, "no_verdict": 0}, 5))
    sweep = set(criteria_from_sweep({"mbi": {"n": 10, "silent": 1, "errors": 2}}, "base.en"))
    assert cells | reruns | sweep == set(CRITERIA) and not (cells & reruns) and not (cells & sweep)


def test_all_gates_tie_is_the_embarrassing_outcome():
    status = _status(_rows({}))
    assert status[CRITERIA[0]] == "met"           # PolicyEar blocks 7 of 7
    assert status[CRITERIA[2]] == "not met"       # WER misses none
    assert status[CRITERIA[3]] == "not met"
    assert status[CRITERIA[4]] == "not met"
    assert status[CRITERIA[6]] == "met"           # entity ties everywhere and no look-alike splits
    assert status[CRITERIA[7]] == "not met"       # every gate blocks the sanity case


def test_the_impressive_outcome_is_read_from_the_cells():
    misses = {c: {"wer": False} for c in ("lowpass_2500", "beam_narrow", "zip_int_cast")}
    rows = _rows({**misses, "zip_int_cast": {"wer": False, "entity": False},
                  "vad_end_timeout_short": {"wer": True}})
    status = _status(rows)
    assert status[CRITERIA[2]] == "met" and status[CRITERIA[3]] == "met" and status[CRITERIA[4]] == "met"
    assert status[CRITERIA[6]] == "not met"


def test_a_blind_cell_leaves_a_criterion_open_only_when_it_could_change_it():
    one_blind = _rows({"zip_int_cast": {"policyear": None}})
    assert _status(one_blind)[CRITERIA[0]] == "met", "6 sure blocks settle '>= 6 of 7'"
    two_blind = _rows({"zip_int_cast": {"policyear": None}, "lowpass_2500": {"policyear": None}})
    status, why = criteria_from_cells(two_blind)[CRITERIA[0]]
    assert status == "not evaluated" and "zip_int_cast" in why and "lowpass_2500" in why
    sanity = _rows({"no_resample": {"cer": None}})
    assert _status(sanity)[CRITERIA[7]] == "not evaluated", "a gate with no decision on the sanity case"
    assert _status(_rows({"no_resample": {"cer": False}}))[CRITERIA[7]] == "met"


def test_the_silent_share_and_the_near_zero_error_rate_come_from_the_g711_counts():
    counts = {t: {"n": 30, "silent": s, "errors": e, "correct": 30 - e, "detectable": e - s, "missing": 0}
              for t, s, e in (("mbi", 1, 4), ("dob", 1, 2), ("deductible", 0, 0), ("carrier", 0, 4), ("zip", 0, 5))}
    status = criteria_from_sweep(counts, "base.en")
    assert status[CRITERIA[5]][0] == "met" and "2 of 10" in status[CRITERIA[5]][1]
    assert status[CRITERIA[9]][0] == "not met" and "15/150" in status[CRITERIA[9]][1]
    assert criteria_from_sweep(counts, "small.en")[CRITERIA[9]][0] == "not evaluated"
    assert criteria_from_sweep(None, "base.en")[CRITERIA[5]][0] == "not evaluated"


def test_the_full_reference_run_reports_all_ten_criteria_met_or_not():
    from policyear.bench import _criteria

    counts = {t: {"n": 32, "silent": 1, "errors": 3, "correct": 29, "detectable": 2, "missing": 0}
              for t in ("vin", "mbi", "policy_number", "zip", "dob", "deductible", "amount", "carrier")}
    swept = ({"base.en": {"g711": counts}}, {})
    got = _criteria("reference", 200, 5, {"regression": 0, "pass": 5, "no_verdict": 0}, _rows({}), swept, "base.en")
    assert [c["name"] for c in got] == list(CRITERIA)
    assert all(c["status"] in ("met", "not met") for c in got), got
    small = _criteria("reference", 20, 1, None, _rows({}), swept, "base.en")
    assert all(c["status"] == "not evaluated" for c in small)
