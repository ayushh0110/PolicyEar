"""The sign-flip test itself (thresholds.py): exact p and rise to block against enumeration, fractional costs, the
blind bar, M per metric, Tarone's K and the movers."""

from __future__ import annotations

import itertools
import random

import pytest

from policyear import thresholds
from policyear.thresholds import (
    critical_rise,
    metric_m,
    min_units,
    movers,
    sign_flip_p,
    sign_flip_test,
    tarone_k,
)


def _flips(diffs: list[float]) -> list[float]:
    mags = [abs(d) for d in diffs if d != 0]
    return [sum(e * a for e, a in zip(signs, mags, strict=True)) for signs in itertools.product((1, -1),
                                                                                                repeat=len(mags))]


def _brute(diffs: list[float], m: int) -> tuple[float, float | None]:
    s = sum(diffs)
    sums = _flips(diffs)
    p = 1.0 if s <= 1e-9 else sum(1 for v in sums if v >= s - 1e-9) / len(sums)
    for v in sorted({round(x, 9) for x in sums}):
        if v > 1e-9 and sum(1 for x in sums if x >= v - 1e-9) / len(sums) <= thresholds.ALPHA / m:
            return p, v
    return p, None


def test_p_and_rise_to_block_equal_the_enumeration():
    rng = random.Random(0)
    for _ in range(300):
        diffs = [rng.choice([0, 1, -1, 2, -2, 3, 1.5, -0.5, 0.1, -0.2]) for _ in range(rng.randint(0, 11))]
        for m in (1, 2, 9):
            p, rise = sign_flip_test(diffs, m)
            want_p, want_rise = _brute(diffs, m)
            assert p == pytest.approx(want_p, abs=1e-12), diffs
            assert (rise is None) == (want_rise is None), (diffs, m, rise, want_rise)
            if rise is not None:
                assert rise == pytest.approx(want_rise, abs=1e-9), (diffs, m)


def test_float_costs_a_few_ulps_off_are_read_as_their_short_fractions():
    """Entity-weighted costs at weight 0.1 sum to 0.30000000000000004 and the like; each still counts as 3/10."""
    diffs = [0.1 + 0.2, 0.3, -0.3, 0.30000000000000004]
    assert sign_flip_p(diffs) == pytest.approx(5 / 16, abs=1e-15)
    assert critical_rise([0.1 + 0.2] * 8, 9) == pytest.approx(2.4)


def test_the_sparse_enumeration_agrees_with_the_dense_one(monkeypatch: pytest.MonkeyPatch):
    rng = random.Random(1)
    cases = [[rng.randint(-4, 6) for _ in range(30)] for _ in range(20)]
    dense = [sign_flip_test(d, 9) for d in cases]
    monkeypatch.setattr(thresholds, "_DENSE_LIMIT", 0)
    for d, want in zip(cases, dense, strict=True):
        got = sign_flip_test(d, 9)
        assert got[0] == pytest.approx(want[0], rel=1e-12) and got[1] == want[1], d


def test_many_units_stay_a_probability_and_one_sided():
    worse = [1] * 60 + [2] * 40 + [-1] * 5
    p, rise = sign_flip_test(worse, 9)
    assert 0 < p < 1e-20 and rise is not None and 0 < rise < sum(worse)
    assert sign_flip_test([-d for d in worse], 9) == (1.0, rise), "the magnitudes alone set the rise to block"


def test_the_blind_bar_and_m_per_metric():
    assert (min_units(9), min_units(1), min_units(2)) == (8, 5, 6)
    assert sign_flip_p([1] * min_units(9)) <= thresholds.ALPHA / 9 < sign_flip_p([1] * (min_units(9) - 1))
    assert metric_m("silent:total") == 9 and metric_m("slot:dob") == 9 and metric_m("eer") == 2
    with pytest.raises(ValueError):
        metric_m("raw_wer")  # a reference row, never gated
    with pytest.raises(ValueError):
        sign_flip_test([1], 0)


def test_tarone_k_against_its_definition():
    """K is the smallest K in 1..M with at most K metrics whose best p, 2^-movers, is at or below ALPHA / K; checked
    against a direct reading on random families, with the corner cases spelled out."""
    def direct(ns: list[int], m: int) -> int:
        return next(k for k in range(1, m + 1) if sum(2.0 ** -n <= thresholds.ALPHA / k for n in ns) <= k)

    rng = random.Random(2)
    for _ in range(2000):
        m = rng.choice((1, 2, 9))
        ns = [rng.randint(0, 14) for _ in range(rng.randint(0, m))]
        assert tarone_k(ns, m) == direct(ns, m), (ns, m)
    assert tarone_k([], 9) == 1 and tarone_k([30], 1) == 1 and tarone_k([30, 30], 2) == 2
    assert tarone_k([6, 6, 6], 9) == 3 and tarone_k([6, 6, 6, 6], 9) == 4, "four reach 0.05 / 3; none 0.05 / 4"
    with pytest.raises(ValueError):
        tarone_k([1] * 10, 9)
    with pytest.raises(ValueError):
        tarone_k([], 0)


def test_movers_read_differences_the_way_the_test_does():
    assert movers([0, 1, -2, 0.0, 0.5]) == 3
    assert movers([(0.1 + 0.2) - 0.3, 1e-12]) == 0, "a few ulps are no difference"
