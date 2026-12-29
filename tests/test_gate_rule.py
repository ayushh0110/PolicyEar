"""Gate edge cases: the units, the rise to block, Tarone's K and the output lines, the
pooled silent total, room from either run, bootstrap copies, float costs, missing metrics and the clip checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from policyear.baselines import EditCounts
from policyear.gate import decide, outcome_lines
from policyear.score import ClipScore, Provenance, RunScore, SlotCounts, aggregate, resample
from policyear.slots import Outcome as SlotOutcome

UTTS = 40


def _score(zip_wrong: Callable[[int], bool] = lambda i: False, ded_wrong: Callable[[int], bool] = lambda i: False,
           zip_silent: Callable[[int], bool] = lambda i: False, ew: Callable[[int], float] = lambda i: 2.0,
           utts: int = UTTS, channels: tuple[str, ...] = ("g711",)) -> RunScore:
    """Per-clip scores for utterances u000.., one ZIP and one deductible observation per clip."""
    clips = []
    for i in range(utts):
        z: SlotOutcome = "silent" if zip_silent(i) else ("detectable" if zip_wrong(i) else "correct")
        d: SlotOutcome = "detectable" if ded_wrong(i) else "correct"
        for ch in channels:
            edits = EditCounts(wer_errors=2, wer_ref=10, words=10, cer_errors=6, cer_ref=50, chars=50,
                               ew_errors=ew(i), ew_weight=16.0, eer_wrong=0, spans=2, raw_errors=2, raw_ref=10)
            clips.append(ClipScore(f"u{i:03d}", ch, (("zip", z), ("deductible", d)), (), edits))
    return aggregate(clips, Path("x"), "heldout", None)


def test_the_rise_to_block_is_reported_in_rate_units_and_none_when_nothing_could_block():
    base = _score()
    outcome = decide(base, _score(zip_wrong=lambda i: i < 3))
    assert outcome.verdict == "pass" and outcome.p_values["slot:zip"] == pytest.approx(1 / 8) and outcome.k == 1
    assert outcome.thresholds["slot:zip"] is None, "three discordant utterances can reach 1/8 at best"
    assert outcome.thresholds["slot:deductible"] is None and outcome.p_values["slot:deductible"] == 1.0
    assert outcome.untestable == ("slot:zip", "slot:deductible", "silent:total")
    assert outcome.movers == {"slot:zip": 3, "slot:deductible": 0, "silent:total": 0}
    lines = outcome_lines(outcome, base)
    assert lines[0] == "family K 1 of M 9"
    assert ("slot zip error 0.0000 -> 0.0750 (delta +0.0750, p 0.125, level 0.05, rise to block n/a) "
            "untestable (3 utterances moved)") in lines
    assert ("slot deductible error 0.0000 -> 0.0000 (delta +0.0000, p 1, level 0.05, rise to block n/a (no change)) "
            "untestable (0 utterances moved)") in lines, "no change reads 'n/a (no change)', not 'rise to block none'"
    blocked = decide(base, _score(zip_wrong=lambda i: i < 9))
    # nine discordant utterances, ZIP the only metric that moved (K = 1): S = 9 reaches 2^-9, S = 7 10/512 <= 0.05,
    # S = 5 46/512 > 0.05, so the rise to block is 7 of 40
    assert blocked.k == 1 and blocked.thresholds["slot:zip"] == pytest.approx(7 / UTTS)
    assert blocked.blocked_on == ("slot:zip",)
    assert any(line.startswith("slot zip error") and line.endswith("level 0.05, rise to block 0.1750) BLOCK")
               for line in outcome_lines(blocked, base))


def test_k_counts_the_metrics_that_moved_enough_and_sets_every_level():
    """ZIP worse in 9 utterances and the deductible in 6 (2^-6 <= 0.05 / 2): K = 2, each tested at 0.025, and the
    deductible, at p 2^-6, blocks too. With the deductible worse in 5: at K = 1 both could reach 0.05, so K = 2, and
    the deductible (best p 2^-5 > 0.025) is untestable and cannot block although its p is under 0.05."""
    base = _score()
    six = decide(base, _score(zip_wrong=lambda i: i < 9, ded_wrong=lambda i: 20 <= i < 26))
    assert six.k == 2 and six.blocked_on == ("slot:zip", "slot:deductible") and six.untestable == ("silent:total",)
    assert any(line.startswith("slot deductible error") and "level 0.025," in line for line in outcome_lines(six, base))
    five = decide(base, _score(zip_wrong=lambda i: i < 9, ded_wrong=lambda i: 20 <= i < 25))
    assert five.k == 2 and five.blocked_on == ("slot:zip",)
    assert five.p_values["slot:deductible"] == pytest.approx(2 ** -5) and "slot:deductible" in five.untestable
    assert five.thresholds["slot:deductible"] is None


def test_room_is_counted_from_either_run():
    """A slot type wrong everywhere in the base and right in 8 utterances of the candidate is seeing (and an
    improvement); the reverse is the same family with the signs flipped, so the blind set does not depend on which
    run is the base."""
    all_wrong, eight_right = _score(zip_wrong=lambda i: True), _score(zip_wrong=lambda i: i >= 8)
    forward, backward = decide(all_wrong, eight_right), decide(eight_right, all_wrong)
    assert forward.verdict == "pass" and "slot:zip" not in forward.blind
    assert backward.verdict == "regression" and backward.blocked_on == ("slot:zip",)
    assert set(forward.blind) == set(backward.blind) and forward.k == backward.k


def test_two_types_each_below_the_bar_do_not_add_up():
    """Each metric is tested on its own: four ZIPs and four deductibles worse (p 2^-4 each, neither can reach 0.05)
    pass; pooling them would be 8 units (2^-8)."""
    outcome = decide(_score(), _score(zip_wrong=lambda i: i < 4, ded_wrong=lambda i: 4 <= i < 8))
    assert outcome.verdict == "pass" and outcome.k == 1, outcome
    assert {"slot:zip", "slot:deductible"} <= set(outcome.untestable)


def test_silent_total_counts_silent_observations_not_errors():
    """ZIPs that turn from detectable to silent leave the ZIP's error count as it was and raise the silent total."""
    base = _score(zip_wrong=lambda i: i < 10)
    cand = _score(zip_wrong=lambda i: i < 10, zip_silent=lambda i: i < 10)
    outcome = decide(base, cand)
    assert outcome.p_values["slot:zip"] == 1.0 and outcome.deltas["slot:zip"] == 0.0
    assert outcome.p_values["silent:total"] == pytest.approx(2 ** -10)
    assert outcome.blocked_on == ("silent:total",)
    assert outcome.deltas["silent:total"] == pytest.approx(10 / (2 * UTTS)), "pooled over ZIP and deductible"


def test_a_bootstrap_copy_is_a_unit_of_its_own():
    """A resample that lists an utterance twice counts it as two units, the same way in base and candidate: eight
    copies of four worse utterances reach 2^-8 and block, where the four utterances alone (2^-4) pass."""
    base, cand = _score(), _score(zip_wrong=lambda i: i < 4)
    draw = [f"u{i:03d}" for i in (0, 0, 1, 1, 2, 2, 3, 3)] + [f"u{i:03d}" for i in range(4, UTTS)]
    assert decide(base, cand).verdict == "pass"
    outcome = decide(resample(base, draw), resample(cand, draw))
    assert outcome.p_values["slot:zip"] == pytest.approx(2 ** -8) and outcome.verdict == "regression"


def test_channels_of_one_utterance_are_pooled_into_one_unit():
    both = ("g711", "g711_loss2")
    outcome = decide(_score(channels=both), _score(zip_wrong=lambda i: i < 4, channels=both))
    assert outcome.p_values["slot:zip"] == pytest.approx(2 ** -4), "4 units of 2, not 8 of 1"
    assert outcome.verdict == "pass"


def test_fractional_costs_are_tested_exactly():
    """The entity-weighted cost moves by 0.5 in eight utterances and by 0.25 in one the other way."""
    cand = _score(ew=lambda i: 2.5 if i < 8 else (1.75 if i == 8 else 2.0))
    outcome = decide(_score(), cand, "entity")
    assert outcome.p_values["ew_wer"] == pytest.approx(2 / 2 ** 9)
    assert outcome.verdict == "regression" and outcome.blocked_on == ("ew_wer",)


def test_improvements_never_block():
    worse, better = _score(zip_wrong=lambda i: i < 30, ew=lambda i: 5.0), _score()
    for gate in ("policyear", "wer", "cer", "entity"):
        assert decide(worse, better, gate).verdict == "pass", gate


def test_a_metric_the_runs_lack_is_no_verdict():
    base = _score()
    bare = replace(base, baselines={k: v for k, v in base.baselines.items() if k != "cer"})
    outcome = decide(bare, bare, "cer")
    assert outcome.verdict == "no_verdict" and "cer" in outcome.reason


def test_different_observation_counts_or_utterances_are_no_verdict():
    outcome = decide(_score(), _score(utts=39))
    assert outcome.verdict == "no_verdict"
    clips = list(_score().per_clip)
    renamed = aggregate([replace(clips[0], utt_id="other"), *clips[1:]], Path("x"), "heldout", None)
    outcome = decide(_score(), renamed)
    assert outcome.verdict == "no_verdict" and "utterances" in outcome.reason


def test_scores_without_per_clip_data_are_no_verdict():
    slots = {"zip": SlotCounts(n=40, correct=40)}
    bare = RunScore(Path("x"), "heldout", 40, slots, {"wer": 0.2}, {"wer": 400})
    for gate in ("policyear", "wer"):
        outcome = decide(bare, bare, gate)
        assert outcome.verdict == "no_verdict" and "per-clip" in outcome.reason


def test_a_slot_rate_over_nothing_is_an_error_not_zero():
    with pytest.raises(ValueError):
        _ = SlotCounts().error_rate


def _with(score: RunScore, keys: set[tuple[str, str, str]], sha: str = "sha", model: str = "m",
          splits: tuple[str, ...] = ("dev", "heldout")) -> RunScore:
    return replace(score, provenance=Provenance(sha, "fixture", model, ("g711",), frozenset(keys), splits))


def test_the_full_clip_key_set_must_match_not_only_the_count():
    keys = {("a" * 12, "g711", "heldout"), ("b" * 12, "g711", "heldout")}
    base = _with(_score(), keys)
    assert decide(base, _with(_score(), keys)).verdict == "pass"
    swapped = _with(_score(), {("a" * 12, "g711", "heldout"), ("c" * 12, "g711", "heldout")})
    outcome = decide(base, swapped)
    assert outcome.verdict == "no_verdict" and "clips" in outcome.reason
    assert "datasets" in decide(base, _with(_score(), keys, sha="other")).reason


def test_a_model_swap_is_gated_on_the_same_clips():
    """Nothing is calibrated per model, so a candidate on another STT model is decided like any other change."""
    keys = {("a" * 12, "g711", "heldout")}
    outcome = decide(_with(_score(), keys), _with(_score(zip_wrong=lambda i: i < 8), keys, model="other"))
    assert outcome.verdict == "regression" and outcome.blocked_on == ("slot:zip",)


def test_a_one_split_candidate_is_compared_over_its_own_split():
    keys = {("a" * 12, "g711", "heldout"), ("b" * 12, "g711", "dev")}
    base = _with(_score(), keys)
    heldout_only = _with(_score(), {("a" * 12, "g711", "heldout")}, splits=("heldout",))
    assert decide(base, heldout_only).verdict == "pass"
    dev_base = _with(_score(), {("b" * 12, "g711", "dev")}, splits=("dev",))
    outcome = decide(dev_base, heldout_only)
    assert outcome.verdict == "no_verdict" and "heldout split" in outcome.reason
