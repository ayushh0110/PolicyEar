"""The gate rule, one for every gate: the exact paired sign-flip test at decision time, its metrics combined by
Tarone's K (sign-flip-tarone). It replaced the first rule, sd-M, which set a threshold per metric from calibration
reruns and false-blocked unchanged reruns on the first sealed set (SEALED.md).

A decision pairs the base and the candidate utterance by utterance on the scored split, every channel of a clip
pooled into its utterance. For each gated metric d_u is the candidate's numerator minus the base's in utterance u
(a slot type's wrong observations, the silent observations pooled over the seeing slot types, word edits, character
edits, the entity-weighted alignment cost, entity spans with an error), S = sum of d_u, and

    p = P(sum over u of e_u * |d_u| >= S),  e_u independent, +1 or -1 with probability 1/2 each

computed by enumerating the distribution (a convolution over the |d_u|, never a sample); p = 1 when S <= 0. When
every |d_u| is 0 or 1 this is the exact McNemar test.

A gate combines its metrics (the family: PolicyEar's seeing slot types and the silent total, entity's ew_wer and
eer, WER or CER alone) by Tarone's discreteness-aware Bonferroni. A metric whose differences are nonzero in n
utterances (its movers) can reach 2^-n at best, whatever the signs. K = tarone_k(movers, M) is the smallest integer
in 1..M such that at most K metrics of the family can reach ALPHA / K; those metrics (testable) block when
p <= ALPHA / K, the others (untestable) cannot block. M bounds K and is fixed by the gate's structure (GATE_M):
PolicyEar 9 (8 slot types + the pooled silent total), WER 1, CER 1, entity 2 (ew_wer, eer). A gate blocks when any
of its metrics blocks.

Under an unchanged rerun each utterance's pair is exchangeable (the channel draws are independent per clip), so
every sign pattern is equally likely. The movers, and room to rise (counted from both runs, gate.py), are functions
of the unordered pairs, so K is fixed under the sign flips, and by Bonferroni over the at most K testable metrics an
unchanged rerun is blocked with probability at most ALPHA, on any bank. Nothing is calibrated: no reruns are needed
before a decision and there is no thresholds file.

No K is below 1, so a metric with fewer than min_units(1) = 5 utterances with room to rise cannot block (gate.py
reports it blind). critical_rise gives the smallest attainable S that would block at ALPHA / K, given its |d_u|:
what the gate reports as the rise to block.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from policyear.slots import SLOT_TYPES

RULE = "sign-flip-tarone"
ALPHA = 0.05
UNIT = "utterance"
ROOM = "either run"  # an utterance has room to rise when either run leaves the metric room (gate.py)
GATE_M: dict[str, int] = {"policyear": len(SLOT_TYPES) + 1, "wer": 1, "cer": 1, "entity": 2}
_METRIC_GATE = {"wer": "wer", "cer": "cer", "ew_wer": "entity", "eer": "entity", "silent:total": "policyear"}
# Differences are read as fractions with denominators up to this, which is exact for counts and for the
# entity-weighted cost at any weight with a short decimal (3, 2.5, 0.1), whose float sums are a few ulps off.
_MAX_DENOMINATOR = 1_000_000
# Above this many lattice steps in all the enumeration runs over the distinct sums instead of a dense array.
_DENSE_LIMIT = 5_000_000


def metric_m(metric: str) -> int:
    """M of the gate a metric belongs to: slot:<type> and silent:total 9, wer and cer 1, ew_wer and eer 2."""
    if metric.startswith("slot:"):
        return GATE_M["policyear"]
    if metric not in _METRIC_GATE:
        raise ValueError(f"no gate gates {metric!r}")
    return GATE_M[_METRIC_GATE[metric]]


def tarone_k(movers: Sequence[int], m: int) -> int:
    """Tarone's K for a family of metrics, each given by its movers (utterances with a nonzero difference): the
    smallest integer K in 1..m such that at most K of them can reach ALPHA / K (2^-movers <= ALPHA / K). 1 for an
    empty family; a ValueError for more metrics than m or m < 1."""
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    if len(movers) > m:
        raise ValueError(f"a family of {len(movers)} metrics, more than M = {m}")
    for k in range(1, m + 1):
        if sum(1 for n in movers if can_reach(n, k)) <= k:
            return k
    return m  # not reached: at K = m at most len(movers) <= m metrics can reach


def can_reach(movers: int, k: int) -> bool:
    """Whether a metric that moved in this many utterances can reach ALPHA / k: its best p is 2^-movers."""
    return 2.0 ** -movers <= ALPHA / k


def movers(diffs: Sequence[float]) -> int:
    """The utterances with a nonzero difference, read the way sign_flip_test reads them (a few ulps are zero)."""
    return sum(1 for d in diffs if Fraction(d).limit_denominator(_MAX_DENOMINATOR) != 0)


def min_units(m: int) -> int:
    """The fewest units with room to rise at which a metric tested at ALPHA / m can block: ceil(log2(m / ALPHA)),
    since its smallest attainable p is 2^-units (8 at 9, 5 at 1, 6 at 2). The gate's blind bar is min_units(1):
    no K is below 1."""
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    return math.ceil(math.log2(m / ALPHA))


def sign_flip_p(diffs: Sequence[float]) -> float:
    """The one-sided p-value of the paired sign-flip test on these per-unit differences (candidate minus base):
    exact, invariant to order and to zero differences; 1 when the sum is not positive or there is no difference."""
    return sign_flip_test(diffs, 1)[0]


def critical_rise(diffs: Sequence[float], m: int) -> float | None:
    """The smallest attainable sum of differences with p <= ALPHA / m (m a gate's M or a decision's K), given these
    differences' magnitudes (the sums the sign flips can reach), or None when none could block."""
    return sign_flip_test(diffs, m)[1]


def sign_flip_test(diffs: Sequence[float], m: int) -> tuple[float, float | None]:
    """(p, critical rise) for one metric tested at ALPHA / m (m a gate's M or a decision's K), from one enumeration
    of the sign-flip distribution."""
    if m < 1:
        raise ValueError(f"M must be at least 1, got {m}")
    values = [Fraction(d).limit_denominator(_MAX_DENOMINATOR) for d in diffs]
    values = [v for v in values if v != 0]
    if not values:
        return 1.0, None
    scale = math.lcm(*(v.denominator for v in values))
    ints = [int(v * scale) for v in values]
    step = math.gcd(*ints)
    ints = [i // step for i in ints]
    unit = Fraction(step, scale)
    mags = [abs(i) for i in ints]
    total = sum(mags)
    # sum(e_u * a_u) = 2T - total, T the sum of the magnitudes whose sign is +1: T is a sum over a random subset.
    # The observed statistic S corresponds to T = the sum of the positive differences.
    observed_t = sum(i for i in ints if i > 0)
    support, probs = _subset_sums(mags, total)
    tail = np.cumsum(probs[::-1])[::-1]  # tail[k] = P(T >= support[k])
    s_observed = 2 * observed_t - total
    p = 1.0 if s_observed <= 0 else min(1.0, float(tail[int(np.searchsorted(support, observed_t))]))
    limit = ALPHA / m
    crit = None
    for k in range(len(support) - 1, -1, -1):  # from the largest T down while its tail stays within the limit
        s = 2 * int(support[k]) - total
        if s <= 0 or tail[k] > limit:
            break
        crit = s
    return p, None if crit is None else float(crit * unit)


def _subset_sums(mags: list[int], total: int) -> tuple[np.ndarray, np.ndarray]:
    """The distribution of a sum over a fair random subset of these positive integers: (sorted support, probs)."""
    if total <= _DENSE_LIMIT:
        dist = np.zeros(total + 1)
        dist[0] = 1.0
        top = 0
        for a in mags:
            shifted = np.zeros_like(dist)
            shifted[a:top + a + 1] = dist[:top + 1]
            dist = 0.5 * (dist + shifted)
            top += a
        support = np.nonzero(dist)[0]
        return support, dist[support]
    sparse: dict[int, float] = {0: 1.0}
    for a in mags:
        nxt: dict[int, float] = {}
        for v, q in sparse.items():
            nxt[v] = nxt.get(v, 0.0) + q / 2
            nxt[v + a] = nxt.get(v + a, 0.0) + q / 2
        sparse = nxt
    keys = sorted(sparse)
    return np.array(keys, dtype=np.int64), np.array([sparse[k] for k in keys])
