"""Edge counts: by-construction rows never count, a cell with no decision is never a miss, every split is listed."""

from __future__ import annotations

from policyear.report import GateRow, edge_counts


def _row(case: str, kind: str, pe: bool | None, wer: bool | None, construction: str = "measured") -> GateRow:
    block = {"policyear": pe, "wer": wer, "cer": wer, "entity": wer}
    return GateRow(case, kind, "audio", construction, block, dict.fromkeys(block, None))


def test_edge_counts_each_split_once_and_never_a_by_construction_row():
    rows = [
        _row("a", "regression", True, False),      # only PolicyEar blocks a regression: edge
        _row("b", "regression", False, True),      # only the baseline blocks a regression: reported beside it
        _row("c", "regression", True, True),       # tie
        _row("d", "regression", None, False),      # PolicyEar blind: undecided, not a miss of either
        _row("e", "lookalike", False, True),       # measured look-alike only the baseline blocks: edge
        _row("f", "lookalike", True, False),       # measured look-alike only PolicyEar blocks: reported
        _row("g", "lookalike", False, True, "by_construction"),   # never counted
        _row("h", "regression", None, None),       # n/a
    ]
    edge = edge_counts(rows)["wer"]
    assert (edge.regressions_only_policyear, edge.lookalikes_only_baseline, edge.ties,
            edge.baseline_only_regressions, edge.lookalikes_only_policyear, edge.undecided) == (1, 1, 1, 1, 1, 2)
    assert edge.edge == 2
    assert set(edge_counts(rows)) == {"wer", "cer", "entity"}


def test_bootstrap_draws_are_seeded_full_length_and_order_free():
    from policyear.report import bootstrap_draws

    ids = [f"u{i:02d}" for i in range(30)]
    first = bootstrap_draws(ids)
    assert len(first) == 20 and all(len(d) == 30 and set(d) <= set(ids) for d in first)
    assert first == bootstrap_draws(list(reversed(ids))), "the draws do not depend on the order of the ids"
    assert first != bootstrap_draws(ids, seed=1)
    assert any(len(set(d)) < 30 for d in first), "with replacement"
