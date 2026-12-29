"""Generator: template bank + catalogue + seed -> dataset (see dataset.py for the layout)."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from policyear.catalogue import Catalogue, load_catalogue
from policyear.dataset import MANIFEST, TRUTH_DIR, Manifest, manifest_paths
from policyear.sealed import verify_sealed
from policyear.spoken import random_value, say
from policyear.templates import DEFAULT_BANK, FLOWS, Template, load_bank, placeholders, split_of

SPLITS = ("dev", "heldout")
# Utterances per split are shared out over the flows in these proportions (largest remainder). Quote intake asks
# five slot types, so it gets the largest share; with the current bank this keeps every slot type at or above 16
# observations per split at n = 200 (test_dataset pins the minimums).
FLOW_SHARES = {"quote_intake": 0.30, "policy_change": 0.24, "medicare_intake": 0.23, "billing_payment": 0.23}
PAUSE_MS = (250, 450)
PAUSE_BEFORE_CLOSER_MS = (700, 900)
# Whisper decodes 30 s windows without timestamps here, so audio past 30 s would be cut at an arbitrary point
# Every turn's bound stays under MAX_CLIP_S: LEAD_TRAIL_S of lead and trail
# silence, its pauses, and SECONDS_PER_CHAR per character of segment text. 0.08 s is the slowest rate over the 140
# first Kokoro renders (0.0704 s per character, af_heart and am_michael at rate 1.0) plus about 14%.
MAX_CLIP_S = 28.0
SECONDS_PER_CHAR = 0.08
LEAD_TRAIL_S = 0.6
MAX_REDRAWS = 50


@dataclass
class _Built:
    segments: list[dict]
    text: str
    written: str
    slots: list[dict]


def generate_dataset(
    out: Path, n: int = 200, seed: int = 0, templates: Path | None = None, expect_sha256: str | None = None
) -> Manifest:
    """n utterances, n/2 from dev templates and n/2 from held-out templates (n even), each split drawn from its own
    random.Random(f"{seed}:{split}").

    expect_sha256: refuse (sealed.SealedMismatch) unless the template file hashes to this value.
    Same arguments give byte-identical files.
    """
    if n <= 0 or n % 2:
        raise ValueError(f"n must be a positive even number, got {n}")
    bank_path = templates or DEFAULT_BANK
    if expect_sha256 is not None:
        verify_sealed(bank_path, expect_sha256)
    bank = load_bank(bank_path)
    catalogue = load_catalogue()

    rows: list[dict[str, Any]] = []
    truths: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    redrawn = dict.fromkeys(FLOWS, 0)
    for split in SPLITS:
        # One random stream per split: adding or changing a dev template leaves every held-out draw as it was.
        rng = random.Random(f"{seed}:{split}")
        for flow, count in _flow_counts(n // 2).items():
            pool = [t for t in bank.templates if t.flow == flow and split_of(t.id) == split]
            if not pool:
                raise ValueError(f"the bank has no {split} template for flow {flow}")
            rng.shuffle(pool)
            for i in range(count):
                template = pool[i % len(pool)]
                utt_id = _new_id(rng, used_ids)
                context, built, redraws = _draw_under_bound(template, rng, catalogue)
                redrawn[flow] += redraws
                rows.append({"utt_id": utt_id, "split": split, "flow": flow, "asked": list(template.asked),
                             "context": context})
                truths.append({"utt_id": utt_id, "template_id": template.id, "text": built.text,
                               "written": built.written, "segments": built.segments, "slots": built.slots})

    paths = _prepare(Path(out))
    rows.sort(key=lambda r: r["utt_id"])
    public = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    paths.utterances_path.write_text(public, encoding="utf-8", newline="\n")
    for truth in truths:
        (paths.truth_dir / f"{truth['utt_id']}.json").write_text(_dump(truth), encoding="utf-8", newline="\n")
    manifest = {
        "seed": seed,
        "n": n,
        "counts": {split: sum(r["split"] == split for r in rows) for split in SPLITS},
        "templates_sha256": bank.sha256,
        "utterances_sha256": hashlib.sha256(public.encode("utf-8")).hexdigest(),
        "redrawn": redrawn,
    }
    (paths.root / MANIFEST).write_text(_dump(manifest), encoding="utf-8", newline="\n")
    return paths


def _flow_counts(total: int) -> dict[str, int]:
    exact = {flow: total * FLOW_SHARES[flow] for flow in FLOWS}
    counts = {flow: int(value) for flow, value in exact.items()}
    by_remainder = sorted(FLOWS, key=lambda f: (-(exact[f] - counts[f]), FLOWS.index(f)))
    for flow in by_remainder[: total - sum(counts.values())]:
        counts[flow] += 1
    return counts


def _new_id(rng: random.Random, used: set[str]) -> str:
    while True:
        candidate = f"{rng.getrandbits(48):012x}"
        if candidate not in used:
            used.add(candidate)
            return candidate


def clip_bound_s(segments: list[dict]) -> float:
    """Upper bound on a rendered turn's length in seconds (see MAX_CLIP_S)."""
    pauses = sum(seg["pause_after_ms"] for seg in segments) / 1000
    return LEAD_TRAIL_S + pauses + SECONDS_PER_CHAR * sum(len(seg["text"]) for seg in segments)


def _draw_under_bound(
    template: Template, rng: random.Random, catalogue: Catalogue
) -> tuple[dict[str, str], _Built, int]:
    """Context and a built turn whose bound is under MAX_CLIP_S, and how many draws were thrown away for it. A turn
    at or over the bound is drawn again (new values and spoken forms, same template, same random stream)."""
    for redraws in range(MAX_REDRAWS + 1):
        context, values = _draw(template, rng, catalogue)
        built = _build(template, values, rng)
        if clip_bound_s(built.segments) < MAX_CLIP_S:
            return context, built, redraws
    raise ValueError(f"template {template.id}: no turn under {MAX_CLIP_S} s in {MAX_REDRAWS + 1} draws")


def _draw(template: Template, rng: random.Random, catalogue: Catalogue) -> tuple[dict[str, str], dict[str, str]]:
    """Public context (what the agent already knows) and the true value of each asked slot."""
    context = {"state": rng.choice(sorted(catalogue.zip_prefixes))}
    carrier = rng.choice(catalogue.carrier_names())  # the caller's carrier, whether asked, known or neither
    if "carrier" in template.context_keys and "carrier" not in template.asked:
        context["carrier"] = carrier
    hidden = {**context, "carrier": carrier}
    medicare = template.flow == "medicare_intake"
    values = {
        slot: carrier if slot == "carrier" else random_value(slot, rng, catalogue, hidden, medicare=medicare)
        for slot in template.asked
    }
    return context, values


def _build(template: Template, values: dict[str, str], rng: random.Random) -> _Built:
    """Expand a template into rendered segments (a slot's chunks become consecutive slot segments) with pauses,
    the spoken text, the written reference and each slot's character spans in both."""
    segments: list[dict] = []
    spoken_spans: dict[str, tuple[int, int]] = {}
    written_parts: list[str] = []
    written_spans: dict[str, tuple[int, int]] = {}
    spoken_len = written_len = 0  # length of the text so far, including the joining spaces

    def add(kind: str, text: str) -> int:
        nonlocal spoken_len
        start = spoken_len + (1 if segments else 0)
        segments.append({"kind": kind, "text": text})
        spoken_len = start + len(text)
        return start

    for seg in template.segments:
        names = placeholders(seg["text"])
        w_start = written_len + (1 if written_parts else 0)
        if not names:
            add(seg["kind"], seg["text"])
            written_parts.append(seg["text"])
        else:
            slot = names[0]
            chunks, written_value = say(slot, values[slot], rng)
            before, after = seg["text"].split("{" + slot + "}")
            pieces = list(chunks)
            pieces[0] = before + pieces[0]
            pieces[-1] = pieces[-1] + after
            starts = [add("slot", piece) for piece in pieces]
            spoken_spans[slot] = (starts[0] + len(before), starts[-1] + len(pieces[-1]) - len(after))
            written_parts.append(before + written_value + after)
            written_spans[slot] = (w_start + len(before), w_start + len(before) + len(written_value))
        written_len = w_start + len(written_parts[-1])

    for i, seg in enumerate(segments):
        if i == len(segments) - 1:
            seg["pause_after_ms"] = 0
        elif i == len(segments) - 2:
            seg["pause_after_ms"] = rng.randint(*PAUSE_BEFORE_CLOSER_MS)
        else:
            seg["pause_after_ms"] = rng.randint(*PAUSE_MS)
    text = " ".join(seg["text"] for seg in segments)
    written = " ".join(written_parts)
    written = written[0].upper() + written[1:] + ("" if written.endswith((".", "!", "?")) else ".")
    slots = [
        {"type": slot, "value": values[slot], "span_spoken": list(spoken_spans[slot]),
         "span_written": list(written_spans[slot])}
        for slot in template.asked
    ]
    return _Built(segments=segments, text=text, written=written, slots=slots)


def _prepare(root: Path) -> Manifest:
    """An empty dataset directory. A directory that already holds a dataset is cleared (its truth and any audio
    rendered from it would no longer match); any other non-empty directory is refused."""
    if root.exists() and any(root.iterdir()):
        if not (root / MANIFEST).is_file():
            raise FileExistsError(f"{root} is not empty and holds no dataset; refusing to write into it")
        for child in root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    paths = manifest_paths(root)
    (root / TRUTH_DIR).mkdir(parents=True, exist_ok=True)
    return paths


def _dump(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
