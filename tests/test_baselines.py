"""Baselines in detail: CER and raw WER on the corpus, entity spans, the weighted alignment and the
denominators the gate's one-unit floor uses."""

from __future__ import annotations

import pytest

from policyear.baselines import (
    entity_denominators,
    entity_spans,
    entity_weighted,
    normalised_cer,
    normalised_chars,
    raw_wer,
)
from policyear.score import baseline_denominators, baseline_scores

REF = "The VIN is 1HGCM 826 33A, from Quillon Indemnity Group. Thanks."


def test_spans_are_numbers_capitals_and_title_case_names_not_sentence_starts_or_i():
    got = [REF[a:b] for a, b in entity_spans(REF)]
    assert got == ["VIN", "1HGCM", "826", "33A", "Quillon Indemnity Group"]
    text = "Okay. I'm in Ohio and I pay $40 on May 3rd."
    assert [text[a:b] for a, b in entity_spans(text)] == ["Ohio", "$40", "May", "3rd"]


def test_an_insertion_inside_a_span_is_an_entity_error_and_one_beside_it_is_not():
    clean = "the vin is 1hgcm 826 33a from quillon indemnity group thanks"
    assert entity_weighted([REF], [clean]) == (0.0, 0.0)
    inside = clean.replace("quillon indemnity", "quillon big indemnity")
    beside = clean.replace("from quillon", "from the quillon")
    ew_inside, eer_inside = entity_weighted([REF], [inside])
    ew_beside, eer_beside = entity_weighted([REF], [beside])
    assert eer_inside == pytest.approx(1 / 5) and eer_beside == 0.0
    assert ew_inside == ew_beside, "an insertion costs 1 wherever it falls"


def test_a_deleted_entity_token_costs_its_weight():
    weight, spans = entity_denominators([REF])
    assert spans == 5
    dropped = "the vin is 1hgcm 33a from quillon indemnity group thanks"
    ew, eer = entity_weighted([REF], [dropped])
    assert ew == pytest.approx(3.0 / weight) and eer == pytest.approx(1 / 5)


def test_corpus_rates_and_denominators():
    refs = ["My ZIP is 90210.", "Pay $40 today."]
    hyps = ["my zip is 90211", "pay $40 today"]
    assert normalised_cer(refs, hyps) == pytest.approx(1 / normalised_chars(refs))
    assert raw_wer(refs, hyps) > 0.0
    scores = baseline_scores(refs, hyps)
    assert set(scores) == {"wer", "cer", "ew_wer", "eer", "raw_wer"}
    units = baseline_denominators(refs)
    assert units["wer"] == 7 and units["cer"] == normalised_chars(refs) and units["eer"] == 3
    with pytest.raises(ValueError):
        normalised_cer([""], ["x"])
