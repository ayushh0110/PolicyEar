"""Per-clip scores: score_run's sums equal the corpus functions exactly, and a resample counts repeats."""

from __future__ import annotations

from pathlib import Path

import pytest

from policyear.dataset import read_truth
from policyear.generate import generate_dataset
from policyear.pipeline import transcribe_dataset
from policyear.render import render_dataset
from policyear.runs import read_run
from policyear.score import baseline_denominators, baseline_scores, resample, score_run


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = generate_dataset(tmp_path_factory.mktemp("ds") / "ds", n=20, seed=5).root
    render_dataset(root, "fixture")
    run = transcribe_dataset(root, "fixture", "base", ("g711_snr10", "g711_loss2"), 0,
                             tmp_path_factory.mktemp("run") / "base")
    return root, run


def test_summed_clip_counts_equal_the_corpus_baselines(scored: tuple[Path, Path]):
    root, run = scored
    score = score_run(root, run, "heldout")
    truth = read_truth(root)
    _, transcripts = read_run(run)
    pairs = [(truth[utt].written, text) for (_, _), (utt, text) in sorted(transcripts.items())
             if utt in {c.utt_id for c in score.per_clip}]
    refs, hyps = [r for r, _ in pairs], [h for _, h in pairs]
    assert score.baselines == baseline_scores(refs, hyps)  # exact: ratios of the same integer (or 1.0/3.0) sums
    assert score.denominators == baseline_denominators(refs)


def test_a_resample_counts_a_repeated_utterance_twice_and_the_identity_resample_is_the_score(
    scored: tuple[Path, Path]
):
    root, run = scored
    score = score_run(root, run, "heldout")
    utts = sorted({c.utt_id for c in score.per_clip})
    same = resample(score, utts)
    assert (same.slots, same.baselines, same.denominators, same.clips) == (
        score.slots, score.baselines, score.denominators, score.clips)
    doubled = resample(score, [utts[0], utts[0]])
    once = resample(score, [utts[0]])
    assert doubled.clips == 2 * once.clips
    assert all(doubled.slots[t].n == 2 * once.slots[t].n for t in once.slots)
    assert doubled.baselines == pytest.approx(once.baselines)
    assert doubled.provenance == score.provenance
