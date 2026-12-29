"""The README's prose numbers: each snippet as written, a {} for every number, and where the number comes from.

A function that also checks the statement around its numbers (who blocked, who passed) returns a value no snippet can
match when the bench says otherwise, so a sentence whose facts changed fails even if its numbers did not. Some claims
fill a {} with a word the bench decides ("none", "two"), which binds a sentence with few or no numbers: the opposite
wording is then in no claim. A few numbers come from a named constant rather than the bench (PRACTICE_FALSE_BLOCKS,
from the study that chose the gate rule); the constant says where each was measured.
"""

from __future__ import annotations

from collections.abc import Sequence

from policyear.bench import CLIP_BOUND_S
from policyear.channel import GATE_LOSS_RATE, GATE_SNR_DB
from policyear.gate import GATES, MIN_INSTANCES
from policyear.readme_check import Claim, Facts, pct, why_parts
from policyear.report import BOOTSTRAP_RESAMPLES
from policyear.thresholds import ALPHA, GATE_M, RULE, min_units

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
WRONG = "(the bench says otherwise)"


def word(n: int) -> str:
    return NUMBER_WORDS.get(n, str(n))


def only_if(condition: bool, values: Sequence[object]) -> list[object]:
    return list(values) if condition else [WRONG] * len(values)


def _headline(f: Facts) -> list[object]:
    slots, g711 = f.base_slots(), f.sweep_cell(f.bench["stt_model"], "g711")
    return [f"{GATE_SNR_DB:g}", f"{GATE_LOSS_RATE * 100:g}", f.total(slots, "errors"), f.total(slots, "n"),
            f.total(g711, "errors"), f.total(g711, "n")]


def _regressions(f: Facts) -> list[dict]:
    return [r for r in f.bench["gate_table"] if r["kind"] == "regression"]


def _blocked_by(f: Facts, gate: str) -> list[str]:
    return [r["case"] for r in _regressions(f) if r["block"][gate] is True]


def _cases(names: Sequence[str]) -> str:
    return ", ".join(f"`{c}`" for c in names)


def _headline_policyear(f: Facts) -> list[object]:
    v, n = f.bench["rerun_verdicts"]["policyear"], f.bench["reruns"]
    pe = _blocked_by(f, "policyear")
    return [len(pe), len(_regressions(f)), _cases(pe), v["regression"], n]


def _headline_entity(f: Facts) -> list[object]:
    """Entity blocks every regression PolicyEar blocks plus the named one, has no rerun block, and PolicyEar has no
    edge over it."""
    pe, ent = _blocked_by(f, "policyear"), _blocked_by(f, "entity")
    extra = [c for c in ent if c not in pe]
    e = f.bench["edge"]["entity"]
    ok = set(pe) <= set(ent) and extra == ["no_vocab_prompt"] and e["edge"] == 0
    return only_if(ok, [len(ent), len(_regressions(f)), f.bench["rerun_verdicts"]["entity"]["regression"],
                        f.bench["reruns"]])


def _text_edges(f: Facts) -> list[object]:
    """PolicyEar's edge over WER is the ZIP bug alone and over CER the two text bugs; no look-alike adds to either."""
    def only_pe(g: str) -> list[str]:
        return [r["case"] for r in _regressions(f) if r["block"]["policyear"] is True and r["block"][g] is False]

    e = f.bench["edge"]
    ok = (only_pe("wer") == ["zip_int_cast"] and sorted(only_pe("cer")) == ["repeated_digit_collapse", "zip_int_cast"]
          and e["wer"]["edge"] == 1 and e["cer"]["edge"] == 2 and all(r["layer"] == "text" for r in _regressions(f)
                                                                      if r["case"] in only_pe("cer")))
    return only_if(ok, [word(len(only_pe("cer")))])


def _zip_diagnosis(f: Facts) -> list[object]:
    cell = f.bench["slot_errors"]["cases"]["zip_int_cast"]
    silent = f.row("zip_int_cast")["deltas"]["policyear"]["silent:total"]
    return [pct(cell["base"]["zip"], cell["n"]["zip"]), pct(cell["candidate"]["zip"], cell["n"]["zip"]),
            "none" if silent <= 0 else WRONG]


def _silent_rare(f: Facts) -> list[object]:
    slots = f.base_slots()
    silent, n = f.total(slots, "silent"), f.total(slots, "n")
    return only_if(silent / n < 0.02, [silent, n])


def _extractor_share(f: Facts) -> list[object]:
    gate, g711 = f.gate_causes(), f.g711_causes()
    return [pct(gate["extractor"], gate["errors"]), pct(g711["extractor"], g711["errors"]), gate["errors"]]


def _not_silent(f: Facts) -> list[object]:
    slots = f.base_slots()
    errors, silent = f.total(slots, "errors"), f.total(slots, "silent")
    return [errors - silent, f.total(slots, "detectable"), f.total(slots, "missing")]


# False blocks measured on practice data in the study that chose the current gate rule, before any held-out or
# sealed number under it: the percentage of unchanged decisions blocked on the fixture (4 datasets, 1,600 decisions)
# and on the dev split two ways (1,500 decisions each: all 100 dev utterances per trial, and a random 50 of them).
# Every gate under Tarone's method, as shipped.
PRACTICE_FALSE_BLOCKS: dict[str, tuple[float, ...]] = {
    "policyear": (1.2, 1.1, 0.8), "wer": (3.4, 3.4, 4.7), "cer": (4.6, 2.5, 3.7), "entity": (2.5, 2.9, 3.2)}


def _practice(f: Facts) -> list[object]:
    pe = PRACTICE_FALSE_BLOCKS["policyear"]
    base = [x for g in GATES[1:] for x in PRACTICE_FALSE_BLOCKS[g]]
    return only_if(max(pe) < min(base), [f"{min(pe):g} to {max(pe):g}%", f"{min(base):g} to {max(base):g}%"])


def _rerun_blocks(f: Facts) -> list[object]:
    """WER and CER each blocked the same number of unchanged reruns; PolicyEar and entity none."""
    v, n = f.bench["rerun_verdicts"], f.bench["reruns"]
    ok = v["wer"]["regression"] == v["cer"]["regression"] > 0 and v["policyear"]["regression"] == 0 \
        and v["entity"]["regression"] == 0
    return only_if(ok, [v["wer"]["regression"], n, "none"])


def _vocab_miss(f: Facts) -> list[object]:
    """no_vocab_prompt: PolicyEar passes, carrier rose and was testable but its p missed the level, entity blocked."""
    row = f.row("no_vocab_prompt")
    cell = f.bench["slot_errors"]["cases"]["no_vocab_prompt"]
    alpha, k = f.bench["threshold_rule"]["alpha"], row["k"]["policyear"]
    p = row["p_values"]["policyear"]["slot:carrier"]
    ok = (row["block"]["policyear"] is False and row["block"]["entity"] is True
          and row["thresholds"]["policyear"]["slot:carrier"] is not None and p > alpha / k
          and cell["candidate"]["carrier"] > cell["base"]["carrier"])
    return only_if(ok, [cell["base"]["carrier"], cell["candidate"]["carrier"], f"{p:.2g}", f"{alpha / k:.3g}", k])


def _vocab_miss_short(f: Facts) -> list[object]:
    return [*_vocab_miss(f)[:2], _vocab_miss(f)[4]]


def _new_rule(f: Facts) -> list[object]:
    rule = f.bench["threshold_rule"]
    return only_if(rule["rule"] == RULE == "sign-flip-tarone",
                   [GATE_M["policyear"], f"{rule['alpha'] * 100:g}"])


def _vad_heldout(f: Facts) -> list[object]:
    cell = f.vad("vad_end_timeout_short", "g711_snr10", "heldout")
    return [cell["slots_lost"], sum(cell[k] for k in ("uncut", "slot_free_only", "slots_lost"))]


def _test_seeds(f: Facts) -> list[object]:
    s = f.bench["rerun_seeds"]
    return only_if(not s["calibration"], [f.bench["reruns"], s["test"][0], s["test"][-1]])


def _wer_misses(f: Facts) -> list[object]:
    regressions = [r for r in _regressions(f) if r["case"] != "no_resample"]
    missed = [r for r in regressions if r["block"]["wer"] is False]
    by_all = [r["case"] for r in missed if all(r["block"][g] is False for g in GATES)]
    return only_if(by_all == ["beam_narrow"], [len(missed), len(regressions), len(by_all), len(missed)])


def _entity_ties(f: Facts) -> list[object]:
    """Entity decides like PolicyEar on every regression but no_vocab_prompt, which it blocks and PolicyEar passes."""
    regs = _regressions(f)
    differ = [r["case"] for r in regs if r["block"]["entity"] != r["block"]["policyear"]]
    row = f.row("no_vocab_prompt")["block"]
    ok = differ == ["no_vocab_prompt"] and row["entity"] is True and row["policyear"] is False
    return only_if(ok, [len(regs) - len(differ), len(regs)])


def _voices(f: Facts) -> list[object]:
    per_voice = f.bench["render"]["per_voice"]
    counts = {c for v in per_voice.values() for c in v.values()}
    return only_if(len(counts) == 1 and f.bench["render"]["rates"] == [1.0], [counts.pop(), "1.0"])


def _redrawn(f: Facts) -> list[object]:
    return [f"{CLIP_BOUND_S:g}", sum(f.manifest["redrawn"].values()), f.manifest["n"]]


def _vad_cause(f: Facts) -> list[object]:
    return [f"{GATE_SNR_DB:g}", f.bench["vad_cut_check"]["timeout_ms"]["vad_end_timeout_short"]]


def _base_closer(f: Facts) -> list[object]:
    over = f.bench["vad_cut_check"]["base_g711_snr10_slot_free_over_seeds"]
    lost = f.vad("base", "g711_snr10", "heldout")
    return only_if(all(f.vad("base", "g711_snr10", s)["slots_lost"] == 0 for s in ("dev", "heldout")),
                   [over["heldout"][0], over["heldout"][1], sum(lost[k] for k in ("uncut", "slot_free_only",
                                                                                 "slots_lost")),
                    over["seeds"][0], over["seeds"][-1]])


def _rule_m(f: Facts) -> list[object]:
    return [ALPHA, ALPHA, GATE_M["policyear"], len(f.bench["slot_types_scored"]), GATE_M["wer"], GATE_M["cer"],
            GATE_M["entity"]]


def _needs(f: Facts) -> list[object]:
    """The fewest utterances worse, none better, at which a metric can block at ALPHA / K, for each K up to
    PolicyEar's M, grouped by K."""
    groups: dict[int, list[int]] = {}
    for k in range(1, GATE_M["policyear"] + 1):
        n = next(u for u in range(1, 64) if 2.0 ** -u <= ALPHA / k)
        groups.setdefault(n, []).append(k)

    def ks(k: list[int]) -> str:
        return f"K {k[0]}" if len(k) == 1 else (f"K {k[0]} or {k[1]}" if len(k) == 2 else f"K {k[0]} to {k[-1]}")

    parts = [f"{n} utterances worse at {ks(k)}" if i == 0 else f"{n} at {ks(k)}"
             for i, (n, k) in enumerate(sorted(groups.items()))]
    return [", ".join(parts)]


def _misses_bullet(f: Facts) -> list[object]:
    beam = f.bench["slot_errors"]["cases"]["beam_narrow"]
    ok = all(f.row("beam_narrow")["block"][g] is False for g in GATES)
    return only_if(ok, [beam["base"]["policy_number"], beam["candidate"]["policy_number"]])


def _lowpass_vin(f: Facts) -> list[object]:
    row = f.row("lowpass_2500")
    blocked, _ = why_parts(row["why"]["policyear"])
    return only_if(blocked == ["slot:vin"], [round(row["stability"]["policyear"] * BOOTSTRAP_RESAMPLES),
                                             BOOTSTRAP_RESAMPLES])


def _zip_table(f: Facts) -> list[object]:
    """The ZIP prefix table decides no base held-out number (no silent ZIP there), and these counts depend on it."""
    zips = f.base_slots()["zip"]
    tiny = {ch: f.sweep_cell("tiny.en", ch) for ch in ("g711", "g711_snr10")}
    dev = f.bench["error_causes"]["base"]["dev"]["g711_snr10"]
    return only_if(zips["silent"] == 0, [
        zips["missing"], zips["detectable"],
        tiny["g711"]["zip"]["silent"], f.total(tiny["g711"], "silent"),
        tiny["g711_snr10"]["zip"]["silent"], f.total(tiny["g711_snr10"], "silent"),
        dev["by_type"]["zip"]["silent"], dev["all"]["silent"]])


def _cpus(f: Facts) -> list[object]:
    return [f.timing["machine"]["cpu_count"]]


def _timing_head(f: Facts) -> list[object]:
    cpus = f.timing["machine"]["cpu_count"]
    return [cpus, min(4, cpus)]


def _calibration_stage(f: Facts) -> tuple[int, float]:
    runs = f.bench["timing"]["runs"]
    chosen = [v for k, v in runs.items() if k.startswith("rerun-")]
    return sum(v["stt_decodes"] for v in chosen), sum(v["elapsed_s"] for v in chosen)


def _without_calibration(f: Facts) -> list[object]:
    decodes, seconds = _calibration_stage(f)
    return only_if(decodes > 0 and not f.bench["rerun_seeds"]["calibration"],
                   [f"{decodes:,}", f"{(f.bench['timing']['elapsed_s'] - seconds) / 60:.0f}"])


def _measure_full(f: Facts) -> list[object]:
    return only_if(_calibration_stage(f)[0] > 0, [f"{f.bench['timing']['elapsed_s'] / 60:.0f}",
                                                  f.timing["machine"]["cpu_count"]])


CLAIMS: tuple[Claim, ...] = (
    # Results
    Claim("It blocked {} of {} planted regressions ({}) and {} of {} unchanged reruns.", _headline_policyear),
    Claim("The entity-span baseline blocked {} of {}, the same ones plus `no_vocab_prompt`, and also {} of {} reruns, "
          "so PolicyEar has no edge over it on this bank.", _headline_entity),
    Claim("Over plain WER its only edge is the ZIP bug; over CER, the {} text bugs (the ZIP bug and the collapsed "
          "doubled digit), both of which I planted.", _text_edges),
    Claim("Through G.711 with {} dB noise or {}% packet loss, base.en got {} of {} slot values wrong ({} of {} on "
          "plain G.711),", _headline),
    Claim("on the ZIP bug, ZIP went from {}% to {}% wrong, and {} of the new wrong values were silent.",
          _zip_diagnosis),
    Claim("Silent errors are rare with Whisper base.en here: {} of {} slot values were wrong and still passed the "
          "format check.", _silent_rare),
    Claim("PolicyEar falsely blocked {} of unchanged reruns, against {} for WER, CER and entity, so PolicyEar is the "
          "conservative gate.", _practice),
    Claim("On the main bank WER and CER each falsely blocked {} of {} unchanged reruns, PolicyEar and entity {}.",
          _rerun_blocks),
    Claim("carrier got worse (from {} to {} wrong) but reached only p {} against a level of {} (K {}, see "
          "Baselines), while entity, which pools every span into a single error rate, blocked it.", _vocab_miss),
    Claim("Splitting its level evenly over PolicyEar's {} metrics made PolicyEar too strict, so the gates now combine "
          "their metrics by Tarone's method, which keeps false blocks at or under {}% by construction.", _new_rule),
    Claim("At least {} to {}% of the {} wrong values are this extractor's misses", _extractor_share),
    Claim("Of the {} that were not silent, {} failed the format check and {} never came out", _not_silent),
    Claim("{} of the {} are a doubled digit or letter that came out single.", lambda f: [
        f.gate_causes()["collapsed_double"], f.gate_causes()["errors"]]),
    Claim("in noise the pipeline's VAD cut slot audio on {} of {} clips.", _vad_heldout),
    Claim("Every call is synthetic: {} Kokoro voices", lambda f: [word(len(f.bench["render"]["per_voice"]))]),
    # The gate table
    Claim("Each row is a case, decided by {} gates on the held-out split", lambda f: [word(len(GATES))]),
    Claim("The unchanged reruns are {} test reruns on held-out (channel seeds {} to {}), each against the same base.",
          _test_seeds),
    Claim("the pipeline's energy VAD cuts slot audio on {} of {} held-out clips, so it is a regression in fact there",
          _vad_heldout),
    Claim("By design, not measured: {} text-layer rewrites",
          lambda f: [word(sum(r["construction"] == "by_construction" for r in f.bench["gate_table"]))]),
    Claim("the share of {} utterance-level bootstrap resamples", lambda f: [BOOTSTRAP_RESAMPLES]),
    Claim("Ties, where PolicyEar and all {} baselines decide alike, are left out of the edge:",
          lambda f: [word(len(GATES) - 1)]),
    # Silent errors
    Claim("`g711_snr10`, {} clips each)", lambda f: [f.manifest["counts"]["heldout"]]),
    # Baselines
    Claim("weighted {} inside spans.", lambda f: [f"{f.bench['entity_weight']:g}"]),
    Claim("slot error rate for each of the {} slot types", lambda f: [len(f.bench["slot_types_scored"])]),
    Claim("and K is the smallest number from {} to M such that", lambda f: [1]),
    Claim("at most K of the gate's metrics can reach {} / K. Those metrics block at p ≤ {} / K, the rest can't block, "
          "and a gate blocks when any metric blocks. M bounds K: PolicyEar {} (the {} slot types and the silent "
          "total), WER {}, CER {}, entity {}.", _rule_m),
    Claim("keeps a gate's false-block rate at or under {}% on any bank.", lambda f: [f"{ALPHA * 100:g}"]),
    Claim("A slot type with fewer than {} held-out values is blind, and so is any metric with fewer than {} utterances "
          "that have room to get worse.", lambda f: [MIN_INSTANCES, min_units(1)]),
    Claim("What a slot type needs to block, with no utterance better: {}.", _needs),
    # Sketch criteria
    Claim("WER misses {} of {}, but {} of the {} is `beam_narrow`, which every gate misses.", _wer_misses),
    Claim("it ties PolicyEar on {} of {} regressions and blocks the other, `no_vocab_prompt`, which PolicyEar passes.",
          _entity_ties),
    # Limitations
    Claim("{} clips each per split, a single render each at rate {},", _voices),
    Claim("Turns whose clip would pass {} s were redrawn ({} of {}),", _redrawn),
    Claim("so under {} dB noise it rises into weak word edges and every pause measures long. The {} ms cut",
          _vad_cause),
    Claim("Checked on the rendered wavs, at the run's channel seed {}:", lambda f: [f.bench["vad_cut_check"]["seed"]]),
    Claim("drops the closer on `g711_snr10` on {} to {} of {} held-out clips at every channel seed from {} to {},",
          _base_closer),
    Claim("On `no_vocab_prompt` carrier went from {} to {} wrong, short of the level at K {}, and entity's pooled span "
          "rate blocked it.", _vocab_miss_short),
    Claim("`beam_narrow` moved policy_number from {} to {} wrong, and every gate passed it.", _misses_bullet),
    Claim("`lowpass_2500` blocked on VIN alone, close to the bar ({} of {} resamples).", _lowpass_vin),
    Claim("every wrong held-out ZIP there was missing ({}) or the wrong length ({}), which the format check catches "
          "without the table. These do depend on it: {} of tiny.en's {} silent values on `g711` and {} of its {} on "
          "`g711_snr10` are ZIPs, and so is {} of the {} silent values on dev `g711_snr10`.", _zip_table),
    Claim("on a {}-CPU cloud sandbox", _cpus),
    # Timing and Reproduce
    Claim("The full reference run, on {} CPUs (`make measure-full`, {} workers):", _timing_head),
    Claim("so it also decoded {} calibration reruns that the current gate doesn't need. Without that stage the same "
          "run takes about {} minutes.", _without_calibration),
    Claim("The last `make measure-full`, with the first rule's calibration reruns, took about {} minutes on {} CPUs;",
          _measure_full),
    # Use it on your own STT
    Claim("gave transcripts identical to the shipped reference base run on {} of {} held-out gate-channel clips",
          lambda f: [f.manifest["counts"]["heldout"] * len(f.bench["channels"])] * 2),
    Claim("On the same {}-CPU machine, with a single thread per worker,", _cpus),
    Claim("since the wavs do not ship (about {} minutes on {} CPUs)", lambda f: [
        f"{f.bench['timing']['render_s'] / 60:.1f}", f.timing["machine"]["cpu_count"]]),
)


# ---- the sealed runs (checked only when their bench.json is given) ------------------------------------------------
# v1 was scored under the first rule (sd-M), so its claims read only its own bench, never the main bank's decisions.


def _sealed(f: Facts) -> Facts:
    if f.sealed is None:
        raise ValueError("sealed claims need the sealed run's bench.json")
    return f.sealed


def _v1(f: Facts) -> Facts:
    """The v1 sealed bench, which ran under the first rule; anything else is the wrong file for these claims."""
    s = _sealed(f)
    if s.bench["threshold_rule"]["rule"] != "sd-M":
        raise ValueError(f"the v1 sealed claims read an sd-M bench, not {s.bench['threshold_rule']['rule']!r}")
    return s


def _sealed_reruns(f: Facts) -> list[object]:
    """PolicyEar's blocks of unchanged test reruns on the v1 bank, and the baselines' (one count for all three)."""
    s = _v1(f)
    v, n = s.bench["rerun_verdicts"], s.bench["reruns"]
    base = {v[g]["regression"] for g in GATES[1:]}
    return only_if(v["policyear"]["regression"] > 0 and len(base) == 1, [v["policyear"]["regression"], n,
                                                                          base.pop(), n])


def _first_rule(f: Facts) -> list[object]:
    s = _v1(f)
    v = s.bench["rerun_verdicts"]["policyear"]
    return only_if(v["regression"] > 0, [s.bench["reruns"] + 1, s.bench["reruns"], v["regression"],
                                         s.bench["reruns"]])


def _regressions_blocked(s: Facts) -> tuple[int, int]:
    rows = [r for r in s.bench["gate_table"] if r["kind"] == "regression"]
    return sum(r["block"]["policyear"] is True for r in rows), len(rows)


def _text_rows(s: Facts) -> list[dict]:
    return [r for r in s.bench["gate_table"] if r["kind"] == "regression" and r["layer"] == "text"]


def _same_plan(f: Facts) -> list[object]:
    s = _v1(f)
    same = all(s.bench[k] == f.bench[k] for k in ("utts", "reruns", "channels", "stt_model"))
    seeds = s.bench["rerun_seeds"]
    return only_if(same and s.bench["sealed"] is True and len(seeds["calibration"]) == len(seeds["test"]),
                   [s.bench["reruns"], s.bench["utts"], len(seeds["calibration"]), len(seeds["test"])])


def _sealed_rises(f: Facts) -> list[object]:
    s = _v1(f)
    return [f"{s.threshold_errors('mbi'):.1f}", f"{s.threshold_errors('policy_number'):.1f}"]


def _sealed_rerun_errors(f: Facts) -> list[object]:
    s = _v1(f)
    tests, base = s.test_rerun_errors(), s.total(s.base_slots(), "errors")
    return only_if(tests[0] < base < tests[-1], [tests[0], tests[-1], base])


def _sealed_all_blocked(f: Facts) -> list[object]:
    s = _v1(f)
    blocked, total = _regressions_blocked(s)
    beam = s.row("beam_narrow")["block"]
    return only_if(blocked == total and beam["policyear"] is True and all(beam[g] is False for g in GATES[1:]),
                   [total])


def _sealed_text(f: Facts) -> list[object]:
    s = _v1(f)
    text = _text_rows(s)
    held = len(text) == 2 and all(r["block"]["policyear"] is True and r["block"]["wer"] is False
                                  and r["block"]["cer"] is False and r["block"]["entity"] is True for r in text)
    return only_if(held, [s.bench["edge"]["entity"]["edge"]])


def _sealed_errors(f: Facts) -> list[object]:
    s = _v1(f)
    slots, g711 = s.base_slots(), s.sweep_cell(s.bench["stt_model"], "g711")
    c, main = s.gate_causes(), f.gate_causes()
    fewer = c["errors"] / c["values"] < main["errors"] / main["values"]
    rare = s.total(slots, "silent") / s.total(slots, "n") < 0.02
    return only_if(fewer and rare, [s.total(slots, "errors"), s.total(slots, "n"), s.total(g711, "errors"),
                                    s.total(g711, "n"), s.total(slots, "silent"), c["extractor"],
                                    pct(c["extractor"], c["errors"])])


SEALED_CLAIMS: tuple[Claim, ...] = (
    # Results: the history
    Claim("My first rule set a threshold per metric from the spread of {} dev draws (the base and {} calibration "
          "reruns). It passed every unchanged rerun on the main bank, then false-blocked {} of {} on the first sealed "
          "set,", _first_rule),
    # Sealed set v1
    Claim("per-metric thresholds from the spread of the base and {} calibration reruns on the bank's dev half, with "
          "the same plan as the main run then ({} utterances, {} calibration and {} test reruns, both gate channels, "
          "base.en).", _same_plan),
    Claim("Under the first rule PolicyEar blocked {} of {} unchanged test reruns there (WER, CER and entity {} of {}).",
          _sealed_reruns),
    Claim("an MBI rise of {} errors blocked, and {} for policy_number.", _sealed_rises),
    Claim("Total slot errors on its test reruns ({} to {}) straddle the base's {},", _sealed_rerun_errors),
    Claim("PolicyEar blocked all {}, including `beam_narrow`, which every baseline passed", _sealed_all_blocked),
    Claim("Both planted bugs passed WER and CER. The entity gate blocked both, so the edge over entity was {}.",
          _sealed_text),
    Claim("base.en got {} of {} slot values wrong ({} of {} on plain G.711), {} were silent, and the extractor lost {} "
          "values Whisper wrote ({}%): fewer wrong values than on the main bank, and silent errors still rare.",
          _sealed_errors),
)


# ---- the v2 sealed run (checked only when measure-sealed-v2/bench.json is given) -----------------------------------
# v2 ran under the current rule from the frozen code (SEALED.md, v2 run plan), so its decisions read like
# the main bank's. A claim that also names a v1 number reads the v1 bench and is unfillable (a KeyError) without it.

# The frozen src_sha256 the v2 plan pre-registered (SEALED.md): the run must have decoded and scored from it.
FROZEN_V2_SRC = "2d025b4b178e02139ec97f9574f52c855b56010efa9821392fb4074d480546e9"


def _v2(f: Facts) -> Facts:
    """The v2 sealed bench: sealed, under the current rule, decoded and scored from the frozen code."""
    if f.sealed_v2 is None:
        raise ValueError("the v2 sealed claims need the v2 sealed run's bench.json")
    s = f.sealed_v2
    if s.bench["threshold_rule"]["rule"] != RULE:
        raise ValueError(f"the v2 sealed claims read a {RULE} bench, not {s.bench['threshold_rule']['rule']!r}")
    return s


def _v1_beside(f: Facts) -> Facts:
    if f.sealed is None:
        raise KeyError("the v1 sealed bench (--sealed)")
    return _v1(f)


def _text_edge(s: Facts) -> list[str]:
    """The planted text bugs, when PolicyEar's whole edge over WER and over CER is exactly them: PolicyEar blocks both,
    WER and CER pass both, and no other row adds to either edge. Empty otherwise."""
    text = sorted(r["case"] for r in _text_rows(s))
    e = s.bench["edge"]

    def only_pe(g: str) -> list[str]:
        return sorted(r["case"] for r in _regressions(s) if r["block"]["policyear"] is True and r["block"][g] is False)

    ok = len(text) == 2 and all(only_pe(g) == text and e[g]["edge"] == len(text)
                                and e[g]["lookalikes_only_baseline"] == 0 for g in ("wer", "cer"))
    return text if ok else []


def _v2_headline(f: Facts) -> list[object]:
    s = _v2(f)
    v = s.bench["rerun_verdicts"]["policyear"]
    pe = _blocked_by(s, "policyear")
    return [len(pe), len(_regressions(s)), _cases(pe), v["regression"], s.bench["reruns"]]


def _v2_entity(f: Facts) -> list[object]:
    """Entity blocks every regression PolicyEar blocks and more, no unchanged rerun, and PolicyEar's edge over it is
    0."""
    s = _v2(f)
    pe, ent = _blocked_by(s, "policyear"), _blocked_by(s, "entity")
    extra = [c for c in ent if c not in pe]
    ok = set(pe) <= set(ent) and extra and s.bench["edge"]["entity"]["edge"] == 0
    return only_if(bool(ok), [len(ent), len(_regressions(s)), _cases(extra),
                              s.bench["rerun_verdicts"]["entity"]["regression"], s.bench["reruns"]])


def _v2_text_edge(f: Facts) -> list[object]:
    text = _text_edge(_v2(f))
    return only_if(bool(text), [word(len(text))])


def _v2_false_blocks(f: Facts) -> list[object]:
    """v1 under the first rule blocked unchanged reruns; v2 under the current rule blocked fewer."""
    v1, v2 = _v1_beside(f), _v2(f)
    a, b = v1.bench["rerun_verdicts"]["policyear"]["regression"], v2.bench["rerun_verdicts"]["policyear"]["regression"]
    return only_if(a > b, [a, v1.bench["reruns"], b, v2.bench["reruns"]])


def _v2_provenance(f: Facts) -> list[object]:
    """Decoded and scored by the same commit from the frozen, clean source tree."""
    p = _v2(f).bench["provenance"]
    d, s = p["decoded_by"], p["scored_by"]
    ok = d == s and d["src_sha256"] == FROZEN_V2_SRC and d["src_dirty"] is False
    return only_if(ok, [d["commit"]])


def _v2_plan(f: Facts) -> list[object]:
    s = _v2(f)
    same = all(s.bench[k] == f.bench[k] for k in ("utts", "reruns", "channels", "stt_model", "threshold_rule"))
    return only_if(same and s.bench["sealed"] is True and not s.bench["rerun_seeds"]["calibration"],
                   [s.bench["utts"], s.bench["reruns"]])


def _v2_reruns(f: Facts) -> list[object]:
    s = _v2(f)
    v, n = s.bench["rerun_verdicts"], s.bench["reruns"]
    base = {v[g]["regression"] for g in GATES[1:]}
    return only_if(len(base) == 1, [v["policyear"]["regression"], n, base.pop(), n])


def _v2_regressions(f: Facts) -> list[object]:
    s = _v2(f)
    counts = {g: len(_blocked_by(s, g)) for g in GATES}
    return only_if(counts["wer"] == counts["cer"], [counts["policyear"], len(_regressions(s)), counts["entity"],
                                                    counts["wer"]])


def _v2_lowpass(f: Facts) -> list[object]:
    """lowpass_2500: PolicyEar passes and entity blocks; errors rose in several slot types, and every metric PolicyEar
    could test stayed above the level."""
    s = _v2(f)
    row = s.row("lowpass_2500")
    base, cand, change = s.case_errors("lowpass_2500")
    alpha, k = s.bench["threshold_rule"]["alpha"], row["k"]["policyear"]
    blocked, untestable = why_parts(row["why"]["policyear"])
    testable = [p for m, p in row["p_values"]["policyear"].items() if m not in untestable]
    rose = sum(d > 0 for d in change.values())
    ok = (row["block"]["policyear"] is False and row["block"]["entity"] is True and not blocked and bool(testable)
          and all(p > alpha / k for p in testable) and cand > base and rose >= 3)
    return only_if(ok, [k, base, cand, rose, "none", f"{alpha / k:.3g}"])


def _v2_all_pass(f: Facts) -> list[object]:
    s = _v2(f)
    return ["every" if all(s.row(c)["block"][g] is False for c in ("beam_narrow", "no_vocab_prompt") for g in GATES)
            else WRONG]


def _v2_edges(f: Facts) -> list[object]:
    """PolicyEar's edge over WER and CER is the two text bugs; over entity it is 0, and entity blocks both bugs, as on
    the main bank."""
    s = _v2(f)
    text, e = _text_edge(s), s.bench["edge"]
    ok = (bool(text) and all(s.row(c)["block"]["entity"] is True for c in text) and e["entity"]["edge"] == 0
          and f.bench["edge"]["entity"]["edge"] == 0)
    return only_if(ok, [e["wer"]["edge"], e["cer"]["edge"], word(len(text)), e["entity"]["edge"]])


def _v2_errors(f: Facts) -> list[object]:
    s = _v2(f)
    slots, g711, c = s.base_slots(), s.sweep_cell(s.bench["stt_model"], "g711"), s.gate_causes()
    return [s.total(slots, "errors"), s.total(slots, "n"), s.total(g711, "errors"), s.total(g711, "n"),
            s.total(slots, "silent"), s.total(g711, "silent"), s.total(g711, "n"), c["extractor"],
            pct(c["extractor"], c["errors"])]


def _v2_zip_diagnosis(f: Facts) -> list[object]:
    """On v2 the ZIP bug blocked on ZIP alone and added no silent value; then the v2 base's silent count on the gate
    channels."""
    s = _v2(f)
    row, cell = s.row("zip_int_cast"), s.bench["slot_errors"]["cases"]["zip_int_cast"]
    blocked, _ = why_parts(row["why"]["policyear"])
    silent = row["deltas"]["policyear"]["silent:total"]
    slots = s.base_slots()
    ok = row["block"]["policyear"] is True and blocked == ["slot:zip"] and silent <= 0
    return only_if(ok, [pct(cell["base"]["zip"], cell["n"]["zip"]), pct(cell["candidate"]["zip"], cell["n"]["zip"]),
                        "none", s.total(slots, "silent"), s.total(slots, "n")])


def _v2_criteria(f: Facts) -> list[object]:
    """The criteria met on v2, by kind, when each line has the same status as on the main bank."""
    s = _v2(f)
    same = [(c["name"], c["status"]) for c in s.bench["criteria"]] == [(c["name"], c["status"])
                                                                        for c in f.bench["criteria"]]

    def met(kind: str) -> list[int]:
        chosen = [c for c in s.bench["criteria"] if c["name"].startswith(kind)]
        return [sum(c["status"] == "met" for c in chosen), len(chosen)]

    return only_if(same, [*met("impressive: "), *met("embarrassing: ")])


SEALED_V2_CLAIMS: tuple[Claim, ...] = (
    # Results: what PolicyEar adds
    Claim("the planted ZIP bug failed the gate on ZIP alone, which went from {}% to {}% wrong with {} of the new wrong "
          "values silent, and {} of {} slot values on the gate channels were silent,", _v2_zip_diagnosis),
    # Results: the headline
    Claim("On it PolicyEar blocked {} of {} planted regressions ({}) and {} of {} unchanged reruns.", _v2_headline),
    Claim("A generic entity-span baseline with no slot catalogue blocked {} of {}, the same ones plus {}, also with {} "
          "of {} reruns, so on unseen wording PolicyEar is not the stronger regression gate.", _v2_entity),
    Claim("Its edge over WER and over CER is the same {} text bugs, which I planted.", _v2_text_edge),
    Claim("my first rule false-blocked {} of {} unchanged reruns on the first sealed set, and the current rule {} of "
          "{} on the second.", _v2_false_blocks),
    # Sealed set v2
    Claim("I scored v2 a single time, as pre-registered, from commit `{}`, with the frozen source hash for decoding "
          "and scoring and no uncommitted changes", _v2_provenance),
    Claim("with the main run's plan: {} utterances, {} test reruns and no calibration reruns, both gate channels, "
          "base.en, so its decisions read like the main bank's.", _v2_plan),
    Claim("PolicyEar blocked {} of {} unchanged test reruns, and WER, CER and entity {} of {} each.", _v2_reruns),
    Claim("PolicyEar blocked {} of {} planted regressions, entity {}, WER and CER {} each.", _v2_regressions),
    Claim("PolicyEar missed `lowpass_2500` at K {}: slot errors rose from {} to {}, spread over {} slot types, and {} "
          "of the metrics it could test reached p {} or below, while entity's pooled span rate blocked it.",
          _v2_lowpass),
    Claim("`beam_narrow` and `no_vocab_prompt` passed {} gate.", _v2_all_pass),
    Claim("PolicyEar's edge is {} over WER and {} over CER, the {} planted text bugs, and {} over entity, which blocks "
          "both, as on the main bank.", _v2_edges),
    Claim("base.en got {} of {} slot values wrong on the gate channels ({} of {} on plain G.711), {} were silent ({} "
          "of {} on plain G.711), and the extractor lost {} values Whisper wrote ({}%).", _v2_errors),
    Claim("{} of {} success criteria met and {} of {} failure criteria, the same lines as on the main bank:",
          _v2_criteria),
)
