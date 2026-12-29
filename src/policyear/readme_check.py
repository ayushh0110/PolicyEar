"""README claim checker: every number in README.md comes from measure/bench.json, measure/day1/timing.json, the
sealed runs' bench.json files or a named code constant, and `policyear check-readme` (make check-readme, part of make
reproduce) fails when one does not.

- Tables sit between `<!-- table: NAME -->` and `<!-- /table: NAME -->`. Each is rendered here from the bench
  (`policyear check-readme --print-tables` prints them) and must match the README byte for byte, so every cell is
  checked.
- Prose: every numeral (a unit glued on or not) and every number word (none, one, once, twice, two to twenty)
  outside tables, code blocks, inline code, HTML comments and link targets must lie inside a claim
  (readme_claims.CLAIMS): a snippet with a {} for each number, filled from the bench, that must occur exactly once
  (whitespace normalised). A claim's own text holds no number, so no number in the README is typed by hand.
- Some claims fill a {} with a word rather than a number ("never", "every", "did not"), computed from the bench, so a
  sentence that says the opposite of the bench fails too. Sentences with no number are checked only where a claim
  binds them.
- The sealed runs' numbers are checked only when their bench.json is given: v1's with `--sealed`, v2's from
  measure-sealed-v2/bench.json beside measure/ (the main bench's directory), found by `main` when the file exists
  (`check_files` and `print_tables` take it as an argument). Without one, its numbers in the README are numbers in no
  claim and its tables are reported as needing it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from policyear.configs import CONFIGS
from policyear.gate import GATES
from policyear.report import BOOTSTRAP_RESAMPLES
from policyear.slots import SLOT_TYPES
from policyear.thresholds import RULE

WORDS = {"none": 0, "one": 1, "once": 1, "twice": 2, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
# A numeral not inside an identifier (g711_snr10, G.711), with or without a unit glued on (1.55x, 10th), or a word.
NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)|\b(?:" + "|".join(WORDS) + r")\b",
                    re.IGNORECASE)
TABLE = re.compile(r"<!-- table: (\w+) -->\n(.*?)\n?<!-- /table: \1 -->", re.DOTALL)
GATE_NAMES = {"policyear": "PolicyEar", "wer": "WER", "cer": "CER", "entity": "entity"}
SPLIT_NAMES = {"dev": "dev", "heldout": "held-out"}


@dataclass(frozen=True)
class Facts:
    """The bench, the timing file and the dataset manifest, with the lookups the README's numbers need."""
    bench: dict
    timing: dict
    manifest: dict  # the dataset's manifest.json, beside bench.json
    sealed: Facts | None = None  # the v1 sealed run's bench (no dataset ships with it, so its manifest is empty)
    sealed_v2: Facts | None = None  # the v2 sealed run's bench, the same way

    @classmethod
    def load(cls, bench: Path, timing: Path, sealed: Path | None = None, sealed_v2: Path | None = None) -> Facts:
        def read(path: Path) -> dict:
            return dict(json.loads(Path(path).read_text(encoding="utf-8")))

        held = cls(read(sealed), read(timing), {}) if sealed is not None else None
        held_v2 = cls(read(sealed_v2), read(timing), {}) if sealed_v2 is not None else None
        return cls(read(bench), read(timing), read(Path(bench).parent / "dataset" / "manifest.json"), held, held_v2)

    def row(self, case: str) -> dict:
        return next(r for r in self.bench["gate_table"] if r["case"] == case)

    def base_slots(self, chans: Sequence[str] | None = None) -> dict[str, dict[str, int]]:
        """Base held-out slot counts summed over the gate channels (or `chans`)."""
        rows = self.bench["silent_errors"]["base"]
        out: dict[str, dict[str, int]] = {}
        for ch in chans or self.bench["channels"]:
            for t, c in rows[ch].items():
                cell = out.setdefault(t, dict.fromkeys(c, 0))
                for k, v in c.items():
                    cell[k] += v
        return out

    def total(self, slots: dict[str, dict[str, int]], key: str) -> int:
        return sum(c[key] for c in slots.values())

    def sweep_cell(self, model: str, channel: str) -> dict[str, dict[str, int]]:
        return self.bench["sweep"][model][channel]

    def causes(self, run: str, split: str, channel: str) -> dict[str, int]:
        return self.bench["error_causes"][run][split][channel]["all"]

    def gate_causes(self) -> dict[str, int]:
        cells = [self.causes("base", "heldout", ch) for ch in self.bench["channels"]]
        return {k: sum(c[k] for c in cells) for k in cells[0]}

    def g711_causes(self) -> dict[str, int]:
        return self.causes(f"sweep-{self.bench['stt_model']}", "heldout", "g711")

    def case_errors(self, case: str) -> tuple[int, int, dict[str, int]]:
        """(base errors, candidate errors, change per slot type) on the case's channels, held-out."""
        cell = self.bench["slot_errors"]["cases"][case]
        return (sum(cell["base"].values()), sum(cell["candidate"].values()),
                {t: cell["candidate"][t] - cell["base"][t] for t in cell["base"]})

    def threshold_errors(self, slot_type: str) -> float:
        """A slot type's threshold as held-out errors on the gate channels (a bench under the first rule, sd-M, which
        had thresholds: the v1 sealed run)."""
        return self.bench["thresholds"][f"slot:{slot_type}"] * self.base_slots()[slot_type]["n"]

    def ties(self, kind: str, blocked: bool) -> list[str]:
        """Measured rows of `kind` on which PolicyEar and every baseline decide alike, all blocking or all passing."""
        return [r["case"] for r in self.bench["gate_table"] if r["kind"] == kind and r["construction"] == "measured"
                and all(r["block"][g] is blocked for g in GATES)]

    def test_rerun_errors(self) -> list[int]:
        return sorted(self.bench["slot_errors"]["test_reruns"].values())

    def vad(self, config: str, channel: str, split: str) -> dict[str, int]:
        return self.bench["vad_cut_check"]["cuts"][config][channel][split]


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.0f}"


def k_of(share: float) -> str:
    return f"{round(share * BOOTSTRAP_RESAMPLES)}"


# ---- tables ------------------------------------------------------------------------------------------------------


def _md(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _cell(row: dict, gate: str) -> str:
    if gate in row["cells"]:
        return row["cells"][gate]
    decision = row["block"][gate]
    return "n/a" if decision is None else ("**BLOCK**" if decision else "pass")


def _gate_rows(f: Facts, construction: str) -> list[list[str]]:
    return [[f"`{r['case']}`", r["kind"], r["layer"], *(_cell(r, g) for g in GATES), r["note"]]
            for r in f.bench["gate_table"] if r["construction"] == construction]


def table_gate(f: Facts) -> str:
    return _md(["case", "kind", "layer", *(GATE_NAMES[g] for g in GATES), "note"], _gate_rows(f, "measured"))


def table_by_design(f: Facts) -> str:
    return _md(["case", "kind", "layer", *(GATE_NAMES[g] for g in GATES), "note"],
               _gate_rows(f, "by_construction"))


def table_stability(f: Facts) -> str:
    def share(v: float | None) -> str:
        return "-" if v is None else f"{k_of(v)}/{BOOTSTRAP_RESAMPLES}"

    return _md(["case", *(GATE_NAMES[g] for g in GATES)],
               [[f"`{r['case']}`", *(share(r["stability"][g]) for g in GATES)] for r in f.bench["gate_table"]])


def table_reruns(f: Facts) -> str:
    n = f.bench["reruns"]
    return _md(["gate", "unchanged test reruns blocked", "passed", "no verdict"],
               [[GATE_NAMES[g], f"{v['regression']}/{n}", f"{v['pass']}/{n}", f"{v['no_verdict']}/{n}"]
                for g, v in ((g, f.bench["rerun_verdicts"][g]) for g in GATES)])


def table_edges(f: Facts) -> str:
    rows = []
    for g in GATES[1:]:
        e = f.bench["edge"][g]
        rows.append([f"vs {GATE_NAMES[g]}", e["edge"], e["regressions_only_policyear"],
                     e["baseline_only_regressions"], e["lookalikes_only_baseline"], e["lookalikes_only_policyear"]])
    return _md(["baseline", "edge", "regressions only PolicyEar blocks", "regressions only the baseline blocks",
                "look-alikes only the baseline blocks", "look-alikes only PolicyEar blocks"], rows)


def table_ties(f: Facts) -> str:
    """Rows on which PolicyEar and every baseline decide alike (the same for each baseline, since all agree)."""
    return _md(["tie", "rows", "cases"],
               [[label, len(cases), ", ".join(f"`{c}`" for c in cases) or "-"]
                for label, cases in (("regression, all block", f.ties("regression", True)),
                                     ("regression, all miss", f.ties("regression", False)),
                                     ("look-alike, all block", f.ties("lookalike", True)),
                                     ("look-alike, all pass", f.ties("lookalike", False)))])


def table_summary(f: Facts) -> str:
    """Per gate: planted regressions and measured look-alikes blocked, unchanged reruns blocked, PolicyEar's edge."""
    rows = [r for r in f.bench["gate_table"] if r["construction"] == "measured"]
    regs = [r for r in rows if r["kind"] == "regression"]
    looks = [r for r in rows if r["kind"] == "lookalike"]
    n = f.bench["reruns"]

    def blocked(chosen: list[dict], gate: str) -> str:
        return f"{sum(r['block'][gate] is True for r in chosen)}/{len(chosen)}"

    return _md(["gate", "planted regressions blocked", "unchanged test reruns blocked", "measured look-alikes blocked",
                "PolicyEar's edge over it"],
               [[GATE_NAMES[g], blocked(regs, g), f"{f.bench['rerun_verdicts'][g]['regression']}/{n}",
                 blocked(looks, g), "-" if g == "policyear" else f.bench["edge"][g]["edge"]] for g in GATES])


def metric_name(metric: str) -> str:
    """slot:vin -> vin, silent:total -> silent total."""
    return metric.removeprefix("slot:").replace("silent:total", "silent total")


def p2(p: float) -> str:
    return f"{p:.2g}"


def why_parts(why: str) -> tuple[list[str], list[str]]:
    """The metrics a gate blocked on and the ones it could not test, from a gate_table row's why line."""
    head, _, tail = why.partition("; untestable at K ")
    blocked = head.removeprefix("blocked on ").split(" at alpha")[0].split(", ") if head.startswith("blocked on ") \
        else []
    untestable = tail.split(": ", 1)[1].split(", ") if tail else []
    return blocked, untestable


def table_policyear_k(f: Facts) -> str:
    """PolicyEar's side of each measured row: K, the level, what blocked, and the closest metric that did not."""
    alpha = f.bench["threshold_rule"]["alpha"]
    rows = []
    for r in f.bench["gate_table"]:
        if r["construction"] != "measured":
            continue
        k, p = r["k"]["policyear"], r["p_values"]["policyear"]
        blocked, untestable = why_parts(r["why"]["policyear"])
        rest = sorted((v, m) for m, v in p.items() if m not in blocked)
        closest = "-" if not rest else (f"{metric_name(rest[0][1])} {p2(rest[0][0])}"
                                        + (" (untestable)" if rest[0][1] in untestable else ""))
        rows.append([f"`{r['case']}`", k, f"{alpha / k:.3g}", ", ".join(map(metric_name, blocked)) or "-", closest])
    return _md(["case", "K", "level (0.05 / K)", "PolicyEar blocked on", "smallest p that did not block"], rows)


def _silent_row(f: Facts, run: str, split: str, channel: str, label: str) -> list[object]:
    c = f.causes(run, split, channel)
    return [label, SPLIT_NAMES[split], f"`{channel}`", c["values"], c["errors"], c["silent"], c["silent_extractor"],
            f"{c['extractor']} ({pct(c['extractor'], c['errors'])}%)", c["collapsed_double"]]


def table_silent(f: Facts) -> str:
    """Whisper base.en + this extractor: every wrong value, its silent share and its cause."""
    model = f.bench["stt_model"]
    rows = []
    for split in ("heldout", "dev"):
        for ch in f.bench["channels"]:
            rows.append(_silent_row(f, "base", split, ch, "base"))
    for ch in ("g711", "clean16k"):
        rows.append(_silent_row(f, f"sweep-{model}", "heldout", ch, "sweep"))
    return _md(["run", "split", "channel", "slot values", "wrong", "silent", "silent, extractor-caused",
                "extractor lost a value Whisper wrote (lower bound)", "a doubled character collapsed"], rows)


def table_by_type(f: Facts) -> str:
    slots = f.base_slots()
    causes = {t: 0 for t in slots}
    for ch in f.bench["channels"]:
        for t, c in f.bench["error_causes"]["base"]["heldout"][ch]["by_type"].items():
            causes[t] += c["extractor"]
    rows = [[t, slots[t]["n"], slots[t]["correct"], slots[t]["silent"], slots[t]["detectable"], slots[t]["missing"],
             causes[t]] for t in SLOT_TYPES if t in slots]
    rows.append(["all", *(f.total(slots, k) for k in ("n", "correct", "silent", "detectable", "missing")),
                 sum(causes.values())])
    return _md(["slot", "values", "correct", "silent", "detectable", "missing", "extractor lost it"], rows)


def table_models(f: Facts) -> str:
    rows = []
    for model, cells in f.bench["sweep"].items():
        sample = f.bench["sweep_sample"][model]
        for ch in sample["channels"]:
            slots = cells[ch]
            joined = f.bench["sweep_joined"][model][ch]
            rows.append([model, f"`{ch}`", "every channel" if model == f.bench["stt_model"] else "sample",
                         f"{f.total(slots, 'errors')}/{f.total(slots, 'n')}",
                         f"{f.total(slots, 'silent')}/{f.total(slots, 'n')}",
                         f"{sum(j['joined'] for j in joined.values())}/{sum(j['n'] for j in joined.values())}",
                         sum(j["joined_correct"] for j in joined.values())])
    return _md(["model", "channel", "run on", "wrong", "silent", "digit values that needed a join", "of those right"],
               rows)


def table_joins(f: Facts) -> str:
    rows = []
    for ch, types in f.bench["format_joined"].items():
        for t, j in types.items():
            kinds = ", ".join(f"{k} {v}" for k, v in sorted(j["kinds"].items()))
            rows.append([f"`{ch}`", t, j["n"], j["joined"], j["joined_correct"], kinds])
    return _md(["channel", "slot", "values", "needed a join", "of those right", "joins by kind"], rows)


MISSES = ("lowpass_2500", "beam_narrow", "no_vocab_prompt")


def table_misses(f: Facts) -> str:
    """Per slot type: base errors and, for each case, the change in errors with PolicyEar's p (untestable: it moved
    in too few utterances to reach the level; blind: too few values)."""
    slots = f.base_slots()
    alpha = f.bench["threshold_rule"]["alpha"]
    cells = {c: (f.case_errors(c)[2], f.row(c)) for c in MISSES}

    def cell(case: str, t: str) -> str:
        change, row = cells[case]
        p = row["p_values"]["policyear"].get(f"slot:{t}")
        if p is None:
            return f"{change[t]:+d}, blind"
        return f"{change[t]:+d}, " + ("untestable" if f"slot:{t}" in why_parts(row["why"]["policyear"])[1]
                                     else f"p {p2(p)}")

    rows = [[t, slots[t]["errors"], *(cell(c, t) for c in MISSES)] for t in SLOT_TYPES if t in slots]
    rows.append(["all", f.total(slots, "errors"), *(f"{sum(cells[c][0].values()):+d}" for c in MISSES)])
    rows.append(["K (level)", "-", *(f"{cells[c][1]['k']['policyear']} ({alpha / cells[c][1]['k']['policyear']:.3g})"
                                     for c in MISSES)])
    return _md(["slot", "base errors", *(f"`{c}`" for c in MISSES)], rows)


def table_vad(f: Facts) -> str:
    rows = []
    for ch in ("clean16k", "g711", "g711_loss2", "g711_snr10"):
        for split in ("dev", "heldout"):
            short, base = f.vad("vad_end_timeout_short", ch, split), f.vad("base", ch, split)
            rows.append([f"`{ch}`", SPLIT_NAMES[split], f"{short['slots_lost']} ({short['slot_segments_lost']})",
                         short["slot_free_only"], short["uncut"], base["slots_lost"], base["slot_free_only"]])
    cut, kept = (f"{f.bench['vad_cut_check']['timeout_ms'][c]:,} ms" for c in ("vad_end_timeout_short", "base"))
    return _md(["channel", "split", f"{cut}: clips losing slot audio (slot segments)", f"{cut}: closer or filler only",
                f"{cut}: uncut", f"{kept} (base): clips losing slot audio", f"{kept} (base): closer or filler only"],
               rows)


CRITERION_KINDS = {"impressive: ": "success: ", "embarrassing: ": "failure: "}  # bench.json's labels -> the README's
# The one criterion whose number measures Whisper and this extractor together, so the README says so in the row.
EXTRACTOR_QUALIFIED = ("slot error rate", "Whisper + extractor slot error rate")


def _criterion_name(name: str) -> str:
    for old, new in CRITERION_KINDS.items():
        if name.startswith(old):
            name = new + name[len(old):]
    return name.replace(">=", "≥").replace("<", "&lt;")


def table_criteria(f: Facts) -> str:
    return _md(["pre-registered criterion", "status", "from the bench"],
               [[_criterion_name(c["name"]), f"**{c['status']}**" if c["status"] == "met" else c["status"],
                 c["why"].replace(*EXTRACTOR_QUALIFIED)] for c in f.bench["criteria"]])


def table_timing(f: Facts) -> str:
    t = f.bench["timing"]
    runs = t["runs"]

    def stage(prefix: str) -> tuple[int, str]:
        chosen = {k: v for k, v in runs.items() if k.startswith(prefix)}
        return sum(v["stt_decodes"] for v in chosen.values()), f"{sum(v['elapsed_s'] for v in chosen.values()):.0f}"

    cases = [k for k in runs if k in CONFIGS and k != "base"]
    case_dec = sum(runs[k]["stt_decodes"] for k in cases)
    case_s = f"{sum(runs[k]['elapsed_s'] for k in cases):.0f}"
    rows = [["Kokoro render", f"{f.bench['render']['clips']} renders", f"{t['render_s']:.0f}"],
            ["base, both splits", *map(str, stage("base"))],
            ["calibration reruns (dev; the first rule only)", *map(str, stage("rerun-"))],
            ["test reruns (held-out)", *map(str, stage("test-"))],
            ["cases (held-out; text cases decode nothing)", str(case_dec), case_s],
            ["silent-error sweep", *map(str, stage("sweep-"))],
            ["whole run, with scoring and the bootstrap", f"{t['stt_decodes']} decodes", f"{t['elapsed_s']:.0f}"]]
    return _md(["step", "STT decodes", "seconds"], rows)


# ---- the sealed run, beside the main one --------------------------------------------------------------------------


def _held(f: Facts) -> Facts:
    if f.sealed is None:
        raise ValueError("the sealed tables need the sealed run's bench.json (--sealed)")
    return f.sealed


def _sealed_rows(f: Facts) -> list[tuple[str, Callable[[Facts], object]]]:
    def gate_wrong(x: Facts) -> str:
        return f"{x.total(x.base_slots(), 'errors')}/{x.total(x.base_slots(), 'n')}"

    def gate_silent(x: Facts) -> str:
        return f"{x.total(x.base_slots(), 'silent')}/{x.total(x.base_slots(), 'n')}"

    def g711(key: str) -> Callable[[Facts], str]:
        def cell(x: Facts) -> str:
            slots = x.sweep_cell(x.bench["stt_model"], "g711")
            return f"{x.total(slots, key)}/{x.total(slots, 'n')}"
        return cell

    def extractor(x: Facts) -> str:
        c = x.gate_causes()
        return f"{c['extractor']} ({pct(c['extractor'], c['errors'])}%)"

    def reruns(x: Facts) -> str:
        n = x.bench["reruns"]
        return " / ".join(f"{x.bench['rerun_verdicts'][g]['regression']}/{n}" for g in GATES)

    def edges(x: Facts) -> str:
        return " / ".join(str(x.bench["edge"][g]["edge"]) for g in GATES[1:])

    def criteria(kind: str) -> Callable[[Facts], str]:
        def cell(x: Facts) -> str:
            chosen = [c for c in x.bench["criteria"] if c["name"].startswith(kind)]
            return f"{sum(c['status'] == 'met' for c in chosen)} of {len(chosen)}"
        return cell

    return [("slot values wrong, gate channels", gate_wrong), ("wrong on plain `g711`", g711("errors")),
            ("silent, gate channels", gate_silent), ("silent on plain `g711`", g711("silent")),
            ("extractor lost a value Whisper wrote (lower bound), gate channels", extractor),
            ("a doubled character collapsed, gate channels", lambda x: x.gate_causes()["collapsed_double"]),
            ("unchanged test reruns blocked (PolicyEar / WER / CER / entity)", reruns),
            ("edge vs WER / CER / entity", edges),
            ("success criteria met", criteria("impressive: ")), ("failure criteria met", criteria("embarrassing: "))]


def table_sealed(f: Facts) -> str:
    held = _held(f)
    return _md(["held-out half of each bank", f"main bank ({rule_of(f)})", f"sealed v1 ({rule_of(held)})"],
               [[label, value(f), value(held)] for label, value in _sealed_rows(f)])


def _decisions(row: dict) -> str:
    return " / ".join("n/a" if row["block"][g] is None else ("BLOCK" if row["block"][g] else "pass") for g in GATES)


def rule_of(f: Facts) -> str:
    """A bench's gate rule, as bench.json names it."""
    return str(f.bench["threshold_rule"]["rule"])


def table_sealed_gate(f: Facts) -> str:
    held = {r["case"]: r for r in _held(f).bench["gate_table"]}
    return _md(["case", "kind", f"main bank ({rule_of(f)}): PolicyEar / WER / CER / entity",
                f"sealed v1 ({rule_of(_held(f))}): same order"],
               [[f"`{r['case']}`", r["kind"], _decisions(r), _decisions(held[r["case"]]) if r["case"] in held else "-"]
                for r in f.bench["gate_table"]])


SEALED_TABLES: dict[str, Callable[[Facts], str]] = {"sealed": table_sealed, "sealed_gate": table_sealed_gate}


# ---- the v2 sealed run, under the current rule ---------------------------------------------------------------------


def _held_v2(f: Facts) -> Facts:
    if f.sealed_v2 is None:
        raise ValueError("the v2 sealed tables need the v2 sealed run's bench.json (measure-sealed-v2)")
    return f.sealed_v2


def table_sealed_v2_summary(f: Facts) -> str:
    """The main summary table, filled from the v2 bench."""
    return table_summary(_held_v2(f))


def table_sealed_v2(f: Facts) -> str:
    """The held-out numbers of all three banks side by side, with the regressions each gate blocked. v1 needs its own
    bench (a KeyError, reported as unfillable, when it is not given)."""
    v2 = _held_v2(f)
    if f.sealed is None:
        raise KeyError("the v1 sealed bench (--sealed), for the v1 column")
    v1 = f.sealed

    def regressions(x: Facts) -> str:
        rows = [r for r in x.bench["gate_table"] if r["kind"] == "regression"]
        return " / ".join(f"{sum(r['block'][g] is True for r in rows)}/{len(rows)}" for g in GATES)

    rows = [("planted regressions blocked (PolicyEar / WER / CER / entity)", regressions), *_sealed_rows(f)]
    return _md(["held-out half of each bank", f"main bank ({rule_of(f)})", f"sealed v1 ({rule_of(v1)})",
                f"sealed v2 ({rule_of(v2)})"], [[label, value(f), value(v1), value(v2)] for label, value in rows])


def table_sealed_v2_gate(f: Facts) -> str:
    v2 = _held_v2(f)
    held = {r["case"]: r for r in v2.bench["gate_table"]}
    return _md(["case", "kind", f"main bank ({rule_of(f)}): PolicyEar / WER / CER / entity",
                f"sealed v2 ({rule_of(v2)}): same order", "sealed v2: PolicyEar's K"],
               [[f"`{r['case']}`", r["kind"], _decisions(r), *((_decisions(held[r["case"]]),
                                                                held[r["case"]]["k"]["policyear"])
                                                               if r["case"] in held else ("-", "-"))]
                for r in f.bench["gate_table"]])


def table_sealed_v2_criteria(f: Facts) -> str:
    return table_criteria(_held_v2(f))


SEALED_V2_TABLES: dict[str, Callable[[Facts], str]] = {
    "sealed_v2_summary": table_sealed_v2_summary, "sealed_v2": table_sealed_v2, "sealed_v2_gate": table_sealed_v2_gate,
    "sealed_v2_criteria": table_sealed_v2_criteria}

TABLES: dict[str, Callable[[Facts], str]] = {
    "gate": table_gate, "by_design": table_by_design, "stability": table_stability, "reruns": table_reruns,
    "edges": table_edges, "ties": table_ties, "silent": table_silent, "by_type": table_by_type, "models": table_models,
    "joins": table_joins, "misses": table_misses, "vad": table_vad, "summary": table_summary,
    "policyear_k": table_policyear_k,
    "criteria": table_criteria, "timing": table_timing,
}


# ---- prose -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """A README snippet with a {} wherever a number stands, and the values that fill them, computed from the bench.
    The filled snippet must occur in the README exactly once (whitespace aside); its literal text holds no number."""
    text: str
    values: Callable[[Facts], Sequence[object]]

    def filled(self, facts: Facts) -> str:
        return " ".join(self.text.format(*self.values(facts)).split())


def _without_code(text: str) -> str:
    return re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), text)


def numbers_in_prose(text: str) -> list[str]:
    """The numbers the checker sees in a piece of prose, as written."""
    return [m.group(0) for m in NUMBER.finditer(_without_code(text))]


def prose(readme: str) -> str:
    """The README without tables, fenced code, HTML comments and link targets, whitespace normalised."""
    text = TABLE.sub(" ", readme)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return " ".join(text.split())


def _dedent(block: str) -> str:
    return "\n".join(line.strip() for line in block.strip().splitlines())


# What a claim or table raises when the bench lacks what it reads: reported as a problem, never a traceback.
UNFILLABLE: tuple[type[Exception], ...] = (KeyError, IndexError)
# A bench.json written under another gate rule or plan can also hold None or another type where a filler expects a
# mapping (a TypeError); with a bench under the current rule a TypeError is a bug in the filler and is raised.
OTHER_RULE_UNFILLABLE: tuple[type[Exception], ...] = (*UNFILLABLE, TypeError)


def unfillable(facts: Facts) -> tuple[type[Exception], ...]:
    """What check() reports as "the bench does not hold it" rather than raises, for these facts."""
    benches = [facts.bench] + [x.bench for x in (facts.sealed, facts.sealed_v2) if x is not None]
    current = all(b.get("threshold_rule", {}).get("rule") == RULE for b in benches)
    return UNFILLABLE if current else OTHER_RULE_UNFILLABLE


def check(readme: str, facts: Facts, claims: Sequence[Claim]) -> list[str]:
    """Every disagreement between the README and the bench, as readable lines; empty when the README holds."""
    problems = []
    catch = unfillable(facts)
    found = {m.group(1): _dedent(m.group(2)) for m in TABLE.finditer(readme)}
    tables = dict(TABLES)
    if facts.sealed is not None:
        tables.update(SEALED_TABLES)
    if facts.sealed_v2 is not None:
        tables.update(SEALED_V2_TABLES)
    for name in sorted(set(found) - set(tables)):
        problems.append(f"table {name}: needs the sealed run's bench.json (--sealed)" if name in SEALED_TABLES
                        else f"table {name}: needs the v2 sealed run's bench.json (measure-sealed-v2)"
                        if name in SEALED_V2_TABLES else f"table {name}: no such table")
    for name, render in tables.items():
        if name not in found:
            problems.append(f"table {name}: not in the README")
            continue
        try:
            rendered = render(facts).strip()
        except catch as exc:
            problems.append(f"table {name}: the bench does not hold what it needs ({type(exc).__name__}: {exc})")
            continue
        if found[name] != rendered:
            problems.append(f"table {name}: differs from the bench (policyear check-readme --print-tables)")
    text = prose(readme)
    covered = [False] * len(text)
    for claim in claims:
        if NUMBER.search(_without_code(claim.text.replace("{}", ""))):
            problems.append(f"claim holds a number outside its placeholders: {claim.text[:70]!r}")
            continue
        try:
            snippet = claim.filled(facts)
        except catch as exc:  # a bench from another rule or plan lacks a key the claim reads
            problems.append(f"claim cannot be filled from the bench ({type(exc).__name__}: {exc}): "
                            f"{claim.text[:70]!r}")
            continue
        starts = [m.start() for m in re.finditer(re.escape(snippet), text)]
        if len(starts) != 1:
            problems.append(f"claim occurs {len(starts)} times, not once, as the bench fills it: {snippet[:90]!r}")
            continue
        for i in range(starts[0], starts[0] + len(snippet)):
            covered[i] = True
    code_free = _without_code(text)
    for match in NUMBER.finditer(code_free):
        if not all(covered[match.start():match.end()]):
            context = code_free[max(0, match.start() - 50):match.end() + 20]
            problems.append(f"number {match.group(0)!r} is in no claim: ...{context}...")
    return problems


def check_files(readme: Path, bench: Path, timing: Path, sealed: Path | None = None,
                sealed_v2: Path | None = None) -> list[str]:
    from policyear.readme_claims import CLAIMS, SEALED_CLAIMS, SEALED_V2_CLAIMS

    facts = Facts.load(bench, timing, sealed, sealed_v2)
    claims = (*CLAIMS, *(SEALED_CLAIMS if sealed is not None else ()),
              *(SEALED_V2_CLAIMS if sealed_v2 is not None else ()))
    return check(Path(readme).read_text(encoding="utf-8"), facts, claims)


def print_tables(bench: Path, timing: Path, sealed: Path | None = None, sealed_v2: Path | None = None) -> str:
    facts = Facts.load(bench, timing, sealed, sealed_v2)
    tables = {**TABLES, **(SEALED_TABLES if sealed is not None else {}),
              **(SEALED_V2_TABLES if sealed_v2 is not None else {})}
    return "\n\n".join(f"<!-- table: {name} -->\n{render(facts)}\n<!-- /table: {name} -->"
                       for name, render in tables.items())


def sealed_v2_beside(bench: Path) -> Path | None:
    """The v2 sealed run's bench.json, measure-sealed-v2/ beside the main bench's directory, when it exists."""
    path = Path(bench).resolve().parent.parent / "measure-sealed-v2" / "bench.json"
    return path if path.is_file() else None


def main(readme: Path, bench: Path, timing: Path, show_tables: bool = False, sealed: Path | None = None,
         sealed_v2: Path | None = None) -> int:
    """`policyear check-readme`. The CLI passes no v2 path, so the v2 bench is looked for beside measure/."""
    sealed_v2 = sealed_v2 if sealed_v2 is not None else sealed_v2_beside(bench)
    if show_tables:
        print(print_tables(bench, timing, sealed, sealed_v2))
        return 0
    problems = check_files(readme, bench, timing, sealed, sealed_v2)
    for line in problems:
        print(f"README: {line}")
    print(f"README claims: {'ok' if not problems else f'{len(problems)} problems'}")
    return 1 if problems else 0
