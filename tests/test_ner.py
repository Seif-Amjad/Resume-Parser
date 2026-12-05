"""Tests for the sliding-window NER helpers and entity-level metrics.

Fast tests need no torch and no model download. The one slow test loads the
real distilbert-base-cased model (about 260 MB the first time) and checks
that a long resume is read through several overlapping windows.
"""

import numpy as np
import pytest

from resumind.parsing.ner import (
    ID_TO_LABEL,
    IGNORE_INDEX,
    LABEL_TO_ID,
    align_labels_to_word_ids,
    bio_tags_to_entities,
    logits_to_bio_tags,
    merge_window_logits,
    predict_tags,
)
from resumind.parsing.ner_data import BIO_LABELS, tokenize_with_spans
from resumind.parsing.ner_metrics import extract_bio_spans, ner_metrics


def logit_row(label, value=1.0):
    """A logits row that strongly favours one label."""
    row = np.zeros(len(BIO_LABELS))
    row[LABEL_TO_ID[label]] = value
    return row


# ---------------------------------------------------------------------------
# Window alignment and merging
# ---------------------------------------------------------------------------


def test_align_labels_to_word_ids_marks_first_subwords():
    word_ids = [None, 0, 0, 1, 2, 2, None]

    labels = align_labels_to_word_ids(word_ids, [3, 5, 7])

    assert labels == [IGNORE_INDEX, 3, IGNORE_INDEX, 5, 7, IGNORE_INDEX, IGNORE_INDEX]


def test_merge_window_logits_averages_overlapping_words():
    name = LABEL_TO_ID["B-NAME"]
    location = LABEL_TO_ID["B-LOCATION"]
    skill = LABEL_TO_ID["B-SKILL"]

    first = np.zeros((5, len(BIO_LABELS)))
    first[1, name] = 2.0
    first[3, location] = 4.0

    second = np.zeros((5, len(BIO_LABELS)))
    second[1, location] = 8.0
    second[3, skill] = 5.0

    window_logits = [first, second]
    window_word_ids = [[None, 0, 0, 1, None], [None, 1, 1, 2, None]]

    merged = merge_window_logits(window_logits, window_word_ids, 4)

    assert merged.shape == (4, len(BIO_LABELS))
    assert merged[0, name] == 2.0
    # Word 1 is in both windows: (4 + 8) / 2 = 6.
    assert merged[1, location] == 6.0
    assert merged[2, skill] == 5.0
    # Word 3 was never in a window, so it falls back to O.
    assert merged[3, LABEL_TO_ID["O"]] == 1.0
    assert np.count_nonzero(merged[3]) == 1


def test_logits_to_bio_tags_uses_argmax_and_repairs_orphans():
    word_logits = [
        logit_row("B-NAME"),
        logit_row("I-NAME"),
        # I-COMPANY after a NAME span is invalid and must become B-COMPANY.
        logit_row("I-COMPANY"),
    ]

    tags = logits_to_bio_tags(word_logits)

    assert tags == ["B-NAME", "I-NAME", "B-COMPANY"]
    for tag in tags:
        assert tag in ID_TO_LABEL.values()


# ---------------------------------------------------------------------------
# Tags to character spans
# ---------------------------------------------------------------------------


def test_bio_tags_to_entities_recovers_character_slices():
    text = "Ali Khan works at Google."
    tokens = tokenize_with_spans(text)
    token_spans = []
    for token, start, end in tokens:
        token_spans.append((start, end))
    tags = ["B-NAME", "I-NAME", "O", "O", "B-COMPANY", "O"]

    entities = bio_tags_to_entities(text, token_spans, tags)

    assert [(entity.text, entity.label) for entity in entities] == [
        ("Ali Khan", "NAME"),
        ("Google", "COMPANY"),
    ]
    for entity in entities:
        assert entity.text == text[entity.start:entity.end]
        assert entity.source == "ner"


def test_bio_tags_to_entities_keeps_adjacent_same_label_spans():
    text = "Ali Khan"
    tokens = tokenize_with_spans(text)
    token_spans = []
    for token, start, end in tokens:
        token_spans.append((start, end))

    entities = bio_tags_to_entities(text, token_spans, ["B-NAME", "B-NAME"])

    assert [entity.text for entity in entities] == ["Ali", "Khan"]
    assert [entity.start for entity in entities] == [0, 4]


def test_extract_bio_spans_handles_stray_i_and_adjacent_b():
    tags = ["I-NAME", "I-NAME", "B-NAME", "I-LOCATION", "O", "B-SKILL", "B-SKILL"]

    spans = extract_bio_spans(tags)

    assert spans == [
        ("NAME", 0, 2),
        ("NAME", 2, 3),
        ("LOCATION", 3, 4),
        ("SKILL", 5, 6),
        ("SKILL", 6, 7),
    ]


# ---------------------------------------------------------------------------
# Entity-level metrics
# ---------------------------------------------------------------------------


def test_ner_metrics_perfect_match_scores_one():
    tags = ["B-NAME", "I-NAME", "O", "B-LOCATION"]

    metrics = ner_metrics([tags], [list(tags)])

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["micro_f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["per_label"]["NAME"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "support": 1.0,
    }


def test_ner_metrics_hand_checked_partial_match():
    true_sequences = [
        ["B-NAME", "I-NAME", "O", "B-LOCATION"],
        ["B-SKILL", "I-SKILL", "O", "O"],
    ]
    predicted_sequences = [
        # NAME is split (wrong end), LOCATION is exact.
        ["B-NAME", "O", "O", "B-LOCATION"],
        # SKILL is at the wrong position.
        ["O", "O", "B-SKILL", "I-SKILL"],
    ]

    metrics = ner_metrics(true_sequences, predicted_sequences)

    # One exact span out of three predicted and three gold spans.
    assert metrics["precision"] == 0.3333
    assert metrics["recall"] == 0.3333
    assert metrics["micro_f1"] == 0.3333
    # Macro F1 over NAME, LOCATION and SKILL: (0 + 1 + 0) / 3.
    assert metrics["macro_f1"] == 0.3333
    assert metrics["per_label"]["LOCATION"]["f1"] == 1.0
    assert metrics["per_label"]["NAME"]["f1"] == 0.0
    assert metrics["per_label"]["SKILL"]["f1"] == 0.0
    assert metrics["per_label"]["SKILL"]["support"] == 1.0


def test_ner_metrics_all_o_documents_score_zero():
    tags = ["O", "O", "O"]

    metrics = ner_metrics([tags], [tags])

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["micro_f1"] == 0.0
    assert metrics["macro_f1"] == 0.0
    assert metrics["per_label"]["NAME"]["support"] == 0.0


def test_ner_metrics_counts_false_positive_on_all_o_document():
    metrics = ner_metrics([["O", "O"]], [["B-NAME", "O"]])

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["per_label"]["NAME"]["precision"] == 0.0
    assert metrics["per_label"]["NAME"]["f1"] == 0.0


# ---------------------------------------------------------------------------
# Slow: the real model and real sliding windows
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_predict_tags_reads_short_and_long_resumes():
    from resumind.parsing.ner import load_ner_model

    tokenizer, model = load_ner_model()
    short_text = "Ali Khan\nEmail: ali@example.com\nSoftware Engineer at Google."
    sentence = (
        "Built data pipelines in Python and deployed machine learning services "
        "on AWS for global customers."
    )
    long_text = " ".join([sentence] * 45)

    long_tokens = []
    for text in (short_text, long_text):
        tokens = []
        for token, start, end in tokenize_with_spans(text):
            tokens.append(token)
        tags = predict_tags(model, tokenizer, tokens)

        assert len(tags) == len(tokens)
        previous = "O"
        for tag in tags:
            assert tag in BIO_LABELS
            if tag.startswith("I-"):
                label = tag[2:]
                assert previous in ("B-" + label, "I-" + label)
            previous = tag
        long_tokens = tokens

    # More than 600 words do not fit one 512-token window.
    assert len(long_tokens) > 600
