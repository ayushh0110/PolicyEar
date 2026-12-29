"""Gate table, edge counts, stability and the pre-registered criteria, printed and written to bench.json."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from policyear.gate import decide
from policyear.score import RunScore, resample

GATE_COLUMNS: tuple[str, ...] = ("policyear", "wer", "cer", "entity")
BY_DESIGN_HEADING = "cost of a WER gate, by design (text layer, slot values untouched)"
CELL_LEGEND = (
    "BLOCK = the gate blocks the change; pass = it lets it through; blind = PolicyEar cannot see any slot type "
    "(no verdict, never a pass); none = no verdict for another reason (the why line names it); n/a = the "
    "backend lacks what the case changes"
)


@dataclass(frozen=True)
class GateRow:
    case: str
    kind: str                         # regression | lookalike
    layer: str
    construction: str                 # measured | by_construction
    block: dict[str, bool | None]     # gate -> True (BLOCK), False (pass), None (n/a or no verdict)
    stability: dict[str, float | None]  # gate -> share of 20 bootstrap resamples agreeing with the decision
    note: str = ""
    cells: dict[str, str] = field(default_factory=dict)  # gate -> printed cell when block alone cannot say it


@dataclass(frozen=True)
class Edge:
    regressions_only_policyear: int   # regressions PolicyEar blocks and this baseline misses
    lookalikes_only_baseline: int     # measured look-alikes this baseline blocks and PolicyEar passes
    ties: int                         # rows where both decide the same
    baseline_only_regressions: int    # regressions this baseline blocks and PolicyEar misses (reported, never hidden)
    lookalikes_only_policyear: int = 0  # measured look-alikes PolicyEar blocks and this baseline passes (reported)
    undecided: int = 0                # rows where either gate has no decision (n/a, blind, no verdict): no count
    ties_block: int = 0               # of the ties, rows both gates block; the rest both pass, so a tie on a
    #                                   regression can be a miss by both

    @property
    def edge(self) -> int:
        """The pre-registered edge figure: regressions only PolicyEar blocks plus measured look-alikes only the baseline
        blocks."""
        return self.regressions_only_policyear + self.lookalikes_only_baseline

    def as_dict(self) -> dict[str, int]:
        return {"edge": self.edge, "regressions_only_policyear": self.regressions_only_policyear,
                "lookalikes_only_baseline": self.lookalikes_only_baseline, "ties": self.ties,
                "baseline_only_regressions": self.baseline_only_regressions,
                "lookalikes_only_policyear": self.lookalikes_only_policyear, "undecided": self.undecided,
                "ties_block": self.ties_block, "ties_pass": self.ties - self.ties_block}


BASELINE_GATES: tuple[str, ...] = GATE_COLUMNS[1:]


def edge_counts(rows: Sequence[GateRow]) -> dict[str, Edge]:
    """Per baseline gate. Rows with construction == 'by_construction' never count toward any field. A miss is a
    decided pass: a cell with no decision (n/a, blind, no verdict) is counted as undecided, never as a miss or a
    block for either gate."""
    measured = [r for r in rows if r.construction != "by_construction"]
    edges = {}
    for gate in BASELINE_GATES:
        tally = dict.fromkeys(("only_pe", "only_base_look", "ties", "only_base_reg", "only_pe_look", "undecided",
                               "ties_block"), 0)
        for row in measured:
            ours, theirs = row.block.get("policyear"), row.block.get(gate)
            if ours is None or theirs is None:
                tally["undecided"] += 1
            elif ours == theirs:
                tally["ties"] += 1
                tally["ties_block"] += int(ours)
            elif row.kind == "regression":
                tally["only_pe" if ours else "only_base_reg"] += 1
            else:
                tally["only_pe_look" if ours else "only_base_look"] += 1
        edges[gate] = Edge(tally["only_pe"], tally["only_base_look"], tally["ties"], tally["only_base_reg"],
                           tally["only_pe_look"], tally["undecided"], tally["ties_block"])
    return edges


def format_edges(edges: dict[str, Edge]) -> list[str]:
    """One line per baseline gate: the edge and every count beside it (by-construction rows left out)."""
    return [f"  vs {gate}: edge {e.edge} ({e.regressions_only_policyear} regressions only PolicyEar blocks + "
            f"{e.lookalikes_only_baseline} measured look-alikes only {gate} blocks); ties {e.ties} "
            f"({e.ties_block} both block, {e.ties - e.ties_block} both pass); "
            f"regressions only {gate} blocks {e.baseline_only_regressions}; measured look-alikes only PolicyEar "
            f"blocks {e.lookalikes_only_policyear}; undecided {e.undecided}"
            for gate, e in edges.items()]


# Stability: utterance-level bootstrap of the held-out split, 20 resamples, seed 0.
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 20, 0
STABILITY_NOTE = (f"stability: share of {BOOTSTRAP_RESAMPLES} utterance-level bootstrap resamples of the held-out "
                  f"split (seed {BOOTSTRAP_SEED}) that give the same decision, base and candidate resampled together, "
                  "each decided by the same test; a stability figure, not independent trials")


def bootstrap_draws(utt_ids: Sequence[str], resamples: int = BOOTSTRAP_RESAMPLES,
                    seed: int = BOOTSTRAP_SEED) -> list[list[str]]:
    """Resamples of the utterances, with replacement, each as long as the list; drawn over the sorted ids so the
    draws do not depend on the order the ids came in."""
    ids = sorted(set(utt_ids))
    if not ids:
        raise ValueError("no utterances to resample")
    rng = np.random.default_rng(seed)
    return [[ids[i] for i in rng.integers(0, len(ids), size=len(ids))] for _ in range(resamples)]


def stability(
    base_at: Callable[[int], RunScore], cand: RunScore, gate: str, verdict: str, draws: Sequence[Sequence[str]],
) -> float:
    """Share of the draws on which the gate reaches the same verdict (regression, pass or no verdict) as on the
    full split. base_at(i) is the base resampled on draw i (the bench caches it across rows); the candidate is
    resampled on the same utterances, and each draw is decided by the same test, a repeated utterance counting as a
    repeated unit."""
    agree = sum(decide(base_at(i), resample(cand, draw), gate).verdict == verdict
                for i, draw in enumerate(draws))
    return agree / len(draws)


RERUNS_CLEAN = "impressive: PolicyEar blocks 0 of 5 unchanged reruns"
# The pre-registered wording, kept as the criterion's name. It was written for the first rule, which set a threshold
# per metric; the current rule has none, so "at its own threshold" reads as "by its own gate rule", the sign-flip test
# at alpha / K.
RERUN_BLOCKED = "embarrassing: PolicyEar blocks an unchanged rerun at its own threshold"
CRITERIA_NOTE = ("the criteria keep their pre-registered wording; there is no threshold now: 'at its own threshold' "
                 "means by the gate's own rule, the sign-flip test at alpha / K")
# The criteria as written down before the first run (README.md, Pre-registered criteria); bench.json reports each as
# met / not met / not evaluated.
CRITERIA: tuple[str, ...] = (
    "impressive: PolicyEar blocks >= 6 of 7 regressions",
    RERUNS_CLEAN,
    "impressive: normalised WER misses >= 3 of the 6 non-sanity regressions",
    "impressive: entity-weighted misses at least one regression PolicyEar blocks",
    "impressive: WER blocks vad_end_timeout_short and PolicyEar passes it",
    "impressive: on G.711, >= 20% of MBI, DOB, deductible and carrier errors are silent",
    "embarrassing: entity-weighted ties on every regression and no measured look-alike splits the gates",
    "embarrassing: some gate misses the no_resample sanity case",
    RERUN_BLOCKED,
    "embarrassing: base.en slot error rate on G.711 near zero (< 2%)",
)


def rerun_criteria(verdicts: dict[str, int] | None, reruns: int) -> dict[str, tuple[str, str]]:
    """The two rerun criteria from PolicyEar's verdicts on the unchanged reruns ({regression, pass, no_verdict}
    counts): criterion name -> (status, why). A block is a block whatever else happened; with no block, any rerun
    PolicyEar reached no verdict on leaves both criteria not evaluated, since a gate that could not see did not
    show it would let an unchanged rerun through."""
    if verdicts is None:
        why = "PolicyEar gate not run"
        return {RERUNS_CLEAN: ("not evaluated", why), RERUN_BLOCKED: ("not evaluated", why)}
    blocked, blind = verdicts["regression"], verdicts["no_verdict"]
    if blocked:
        why = f"PolicyEar blocked {blocked} of {reruns} unchanged reruns"
        return {RERUNS_CLEAN: ("not met", why), RERUN_BLOCKED: ("met", why)}
    if blind:
        why = f"PolicyEar reached no verdict on {blind} of {reruns} unchanged reruns"
        return {RERUNS_CLEAN: ("not evaluated", why), RERUN_BLOCKED: ("not evaluated", why)}
    why = f"PolicyEar passed all {reruns} unchanged reruns with a verdict"
    return {RERUNS_CLEAN: ("met" if reruns == 5 else "not evaluated", why), RERUN_BLOCKED: ("not met", why)}


# The pre-registered criteria from the gate table's own cells. A cell with no decision (n/a, blind, no verdict) could
# have gone either way, so a criterion is met or not met only when the decided cells settle it whichever way the
# undecided ones would have gone; otherwise it is not evaluated, naming the cells. Never a guess in either direction.
SILENT_SHARE_TYPES = ("mbi", "dob", "deductible", "carrier")
SILENT_SHARE_MIN, NEAR_ZERO_ERROR = 0.20, 0.02  # the criteria's 20% and "< 2%"
CRITERIA_CHANNEL = "g711"                        # "on G.711": the plain G.711 channel of the sweep, held-out


def _settled(lowest: bool, highest: bool, why: str, undecided: Sequence[str]) -> tuple[str, str]:
    """(status, why) from the criterion's value with every undecided cell set against it and in its favour."""
    if lowest == highest:
        return ("met" if lowest else "not met"), why
    return "not evaluated", f"{why}; depends on cells with no decision: {', '.join(undecided)}"


def _cells(rows: Sequence[GateRow], gate: str, chosen: Sequence[str]) -> dict[str, bool | None]:
    by_case = {r.case: r for r in rows}
    return {case: by_case[case].block.get(gate) for case in chosen if case in by_case}


def _at_least(cells: dict[str, bool | None], want: bool, k: int, gate: str, what: str) -> tuple[str, str]:
    sure = [c for c, v in cells.items() if v is want]
    open_ = [f"{c} ({gate})" for c, v in cells.items() if v is None]
    why = f"{gate} {what} {len(sure)} of {len(cells)}: {', '.join(sure) or 'none'}"
    return _settled(len(sure) >= k, len(sure) + len(open_) >= k, why, open_)


def criteria_from_cells(rows: Sequence[GateRow]) -> dict[str, tuple[str, str]]:
    """The six criteria the gate table decides: criterion name -> (status, why)."""
    regressions = [r.case for r in rows if r.kind == "regression"]
    out = {CRITERIA[0]: _at_least(_cells(rows, "policyear", regressions), True, 6, "PolicyEar", "blocks")}
    non_sanity = [c for c in regressions if c != "no_resample"]
    out[CRITERIA[2]] = _at_least(_cells(rows, "wer", non_sanity), False, 3, "normalised WER", "misses (passes)")

    # entity-weighted misses at least one regression PolicyEar blocks
    pairs = [(c, _cells(rows, "policyear", [c])[c], _cells(rows, "entity", [c])[c]) for c in regressions]
    sure = [c for c, pe, en in pairs if pe is True and en is False]
    could = [c for c, pe, en in pairs if pe is not False and en is not True]
    open_ = [c for c in could if c not in sure]
    out[CRITERIA[3]] = _settled(bool(sure), bool(could), "regressions PolicyEar blocks and entity passes: "
                                + (", ".join(sure) or "none"), open_)

    # WER blocks vad_end_timeout_short and PolicyEar passes it
    case = "vad_end_timeout_short"
    if case in {r.case for r in rows}:
        wer, pe = _cells(rows, "wer", [case])[case], _cells(rows, "policyear", [case])[case]
        open_ = [f"{case} ({g})" for g, v in (("wer", wer), ("policyear", pe)) if v is None]
        why = f"{case}: wer {_word(wer)}, PolicyEar {_word(pe)}"
        out[CRITERIA[4]] = _settled(wer is True and pe is False, wer is not False and pe is not True, why, open_)

    # entity-weighted ties on every regression and no measured look-alike splits the gates
    ties_low = all(pe is not None and pe == en for _, pe, en in pairs)
    ties_high = all(pe is None or en is None or pe == en for _, pe, en in pairs)
    looks = [r for r in rows if r.kind == "lookalike" and r.construction == "measured"]
    split_sure = [r.case for r in looks if r.block.get("policyear") is not None
                  and any(r.block.get(g) is not None and r.block.get(g) != r.block.get("policyear")
                          for g in BASELINE_GATES)]
    split_could = [r.case for r in looks if any(r.block.get(g) is None or r.block.get(g) != r.block.get("policyear")
                                                 for g in BASELINE_GATES)]
    open_ = sorted({c for c, pe, en in pairs if pe is None or en is None} | (set(split_could) - set(split_sure)))
    tied = sum(pe is not None and pe == en for _, pe, en in pairs)
    why = (f"entity ties PolicyEar on {tied} of {len(pairs)} regressions; measured look-alikes where a baseline and "
           f"PolicyEar differ: {', '.join(split_sure) or 'none'}")
    out[CRITERIA[6]] = _settled(ties_low and not split_could, ties_high and not split_sure, why, open_)

    # some gate misses the no_resample sanity case
    if "no_resample" in {r.case for r in rows}:
        cells = {g: _cells(rows, g, ["no_resample"])["no_resample"] for g in GATE_COLUMNS}
        missed = [g for g, v in cells.items() if v is False]
        open_ = [f"no_resample ({g})" for g, v in cells.items() if v is None]
        why = f"no_resample passed by: {', '.join(missed) or 'no gate'}"
        out[CRITERIA[7]] = _settled(bool(missed), bool(missed or open_), why, open_)
    return out


def _word(decision: bool | None) -> str:
    return "no decision" if decision is None else ("blocks" if decision else "passes")


def criteria_from_sweep(counts: dict[str, dict[str, int]] | None, model: str) -> dict[str, tuple[str, str]]:
    """The two criteria the silent-error table decides, from the bench model's base run on the plain G.711 channel
    (held-out): slot type -> {n, silent, errors, ...}. None when the sweep did not run that channel."""
    share, near_zero = CRITERIA[5], CRITERIA[9]
    if counts is None:
        why = f"no {model} run on {CRITERIA_CHANNEL} (the silent-error sweep did not run)"
        return {share: ("not evaluated", why), near_zero: ("not evaluated", why)}
    errors = sum(counts[t]["errors"] for t in SILENT_SHARE_TYPES if t in counts)
    silent = sum(counts[t]["silent"] for t in SILENT_SHARE_TYPES if t in counts)
    each = ", ".join(f"{t} {counts[t]['silent']}/{counts[t]['errors']}" for t in SILENT_SHARE_TYPES if t in counts)
    if errors:
        status = "met" if silent / errors >= SILENT_SHARE_MIN else "not met"
        share_why = f"{model} {CRITERIA_CHANNEL}: {silent} of {errors} errors silent ({silent / errors:.0%}; {each})"
    else:
        status, share_why = "not met", f"{model} {CRITERIA_CHANNEL}: no errors on these types, so none silent"
    out = {share: (status, share_why)}
    n = sum(c["n"] for c in counts.values())
    wrong = sum(c["errors"] for c in counts.values())
    if model != "base.en":
        out[near_zero] = ("not evaluated", f"the bench ran {model}, not base.en")
    else:
        rate = wrong / n
        out[near_zero] = ("met" if rate < NEAR_ZERO_ERROR else "not met",
                          f"base.en {CRITERIA_CHANNEL}: slot error rate {wrong}/{n} = {rate:.1%}")
    return out


def cell(row: GateRow, gate: str) -> str:
    if gate in row.cells:
        return row.cells[gate]
    decision = row.block.get(gate)
    return "n/a" if decision is None else ("BLOCK" if decision else "pass")


def format_stability(rows: Sequence[GateRow], resamples: int = BOOTSTRAP_RESAMPLES) -> str:
    """One line per row with a decided cell: agreeing resamples out of `resamples` per gate, '-' where the cell is
    n/a."""
    widths = (24,) + (10,) * len(GATE_COLUMNS)

    def share(value: float | None) -> str:
        return "-" if value is None else f"{round(value * resamples)}/{resamples}"

    lines = [" ".join(v.ljust(w) for v, w in zip(("case", *GATE_COLUMNS), widths, strict=True)).rstrip()]
    for row in rows:
        values = (row.case, *(share(row.stability.get(g)) for g in GATE_COLUMNS))
        lines.append(" ".join(v.ljust(w) for v, w in zip(values, widths, strict=True)).rstrip())
    return "\n".join(lines)


def format_gate_table(rows: Sequence[GateRow]) -> str:
    """Rows in CASES order; by-construction rows in a separate block headed
    'cost of a WER gate, by design (text layer, slot values untouched)'. Cells: BLOCK, pass, n/a
    (and blind or none, as the row's cells say)."""
    widths = (24, 11) + (10,) * len(GATE_COLUMNS)
    header = ("case", "kind") + GATE_COLUMNS + ("note",)

    def line(values: Sequence[str]) -> str:
        cols = [v.ljust(w) for v, w in zip(values, widths, strict=False)]
        return (" ".join(cols) + " " + " ".join(values[len(widths):])).rstrip()

    def block(chosen: Sequence[GateRow]) -> list[str]:
        return [line([r.case, r.kind, *(cell(r, g) for g in GATE_COLUMNS), r.note]) for r in chosen]

    measured = [r for r in rows if r.construction != "by_construction"]
    designed = [r for r in rows if r.construction == "by_construction"]
    out = [line(header), *block(measured)]
    if designed:
        out += ["", BY_DESIGN_HEADING, *block(designed)]
    return "\n".join(out)
