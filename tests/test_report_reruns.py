"""A gate that reached no verdict on an unchanged rerun is never counted as having let it through."""

from __future__ import annotations

from policyear.bench import _blocks_if_decided, _rerun_summary
from policyear.report import RERUN_BLOCKED, RERUNS_CLEAN, rerun_criteria


def _counts(regression: int, passed: int, no_verdict: int) -> dict[str, int]:
    return {"regression": regression, "pass": passed, "no_verdict": no_verdict}


def test_blind_reruns_leave_both_rerun_criteria_not_evaluated():
    status = rerun_criteria(_counts(0, 3, 2), 5)
    assert status[RERUNS_CLEAN][0] == "not evaluated" and status[RERUN_BLOCKED][0] == "not evaluated"
    assert "no verdict on 2 of 5" in status[RERUNS_CLEAN][1]


def test_a_real_block_decides_both_criteria_even_beside_blind_reruns():
    status = rerun_criteria(_counts(1, 0, 4), 5)
    assert status[RERUNS_CLEAN][0] == "not met" and status[RERUN_BLOCKED][0] == "met"


def test_five_decided_passes_meet_the_clean_criterion():
    status = rerun_criteria(_counts(0, 5, 0), 5)
    assert status[RERUNS_CLEAN][0] == "met" and status[RERUN_BLOCKED][0] == "not met"
    assert rerun_criteria(_counts(0, 2, 0), 2)[RERUNS_CLEAN][0] == "not evaluated", "the criterion says 5 reruns"


def test_blocked_count_is_withheld_when_any_rerun_had_no_verdict():
    assert _blocks_if_decided(_counts(0, 0, 2)) is None
    assert _blocks_if_decided(_counts(0, 2, 0)) == 0
    assert _rerun_summary("policyear", _counts(0, 0, 2), 2) == "policyear 0/2 blocked, 0/2 pass, 2/2 no verdict"
    assert _rerun_summary("wer", _counts(0, 2, 0), 2) == "wer 0/2 blocked, 2/2 pass"
