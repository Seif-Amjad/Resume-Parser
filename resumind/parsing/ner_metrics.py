"""Strict entity-level (CoNLL / seqeval) metrics for BIO tag sequences.

Written with plain Python so CI needs no ``seqeval`` install. A predicted
span counts only when its label and its exact start and end token match a
gold span in the same document; there is no partial credit for a span with
the right label but the wrong boundaries.

``start`` and ``end`` are token indices and ``end`` is exclusive, the same
convention as ``extract_bio_spans`` and the rest of the repo.
"""

from resumind.parsing.ner_data import ENTITY_LABELS


def extract_bio_spans(tags):
    """Return (label, start, end) spans from a BIO tag sequence.

    A span starts at ``B-X`` and continues through ``I-X`` of the same label.
    A stray ``I-X`` (one that does not follow X) is treated as the start of a
    new span, so a malformed sequence still gives usable spans.
    """
    spans = []
    current_label = None
    current_start = 0

    for index, tag in enumerate(tags):
        label = None
        inside = False
        if tag.startswith("B-"):
            label = tag[2:]
        elif tag.startswith("I-"):
            label = tag[2:]
            inside = True

        # A continuation of the current span: nothing to close or start.
        if inside and current_label == label:
            continue

        if current_label is not None:
            spans.append((current_label, current_start, index))

        if label is None:
            current_label = None
        else:
            current_label = label
            current_start = index

    if current_label is not None:
        spans.append((current_label, current_start, len(tags)))
    return spans


def safe_divide(numerator, denominator):
    """Numerator / denominator, or 0.0 when the denominator is zero."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def f1_score(precision, recall):
    """Harmonic mean of precision and recall, or 0.0 when both are zero."""
    total = precision + recall
    if total == 0:
        return 0.0
    return 2 * precision * recall / total


def label_scores(correct, predicted, support):
    """Precision, recall, F1 and support for one label, rounded for the report."""
    precision = safe_divide(correct, predicted)
    recall = safe_divide(correct, support)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1_score(precision, recall), 4),
        "support": float(support),
    }


def ner_metrics(true_sequences, predicted_sequences):
    """Entity-level precision, recall and F1 over all documents.

    ``true_sequences`` and ``predicted_sequences`` are lists of BIO tag lists,
    one list per document. The result holds overall micro scores, the macro F1
    averaged over labels with gold spans, and per-label scores.
    """
    if len(true_sequences) != len(predicted_sequences):
        raise ValueError(
            "true_sequences and predicted_sequences must have the same length, "
            f"got {len(true_sequences)} and {len(predicted_sequences)}"
        )

    true_by_label = {}
    predicted_by_label = {}
    correct_by_label = {}
    for label in ENTITY_LABELS:
        true_by_label[label] = 0
        predicted_by_label[label] = 0
        correct_by_label[label] = 0

    for doc_index in range(len(true_sequences)):
        true_spans = set()
        for label, start, end in extract_bio_spans(true_sequences[doc_index]):
            true_spans.add((label, start, end))
            true_by_label[label] += 1

        predicted_spans = set()
        for label, start, end in extract_bio_spans(predicted_sequences[doc_index]):
            predicted_spans.add((label, start, end))
            predicted_by_label[label] += 1

        for span in predicted_spans:
            if span in true_spans:
                correct_by_label[span[0]] += 1

    per_label = {}
    f1_values = []
    for label in ENTITY_LABELS:
        scores = label_scores(
            correct_by_label[label],
            predicted_by_label[label],
            true_by_label[label],
        )
        per_label[label] = scores
        if scores["support"] > 0:
            precision = safe_divide(correct_by_label[label], predicted_by_label[label])
            recall = safe_divide(correct_by_label[label], true_by_label[label])
            f1_values.append(f1_score(precision, recall))

    total_correct = 0
    total_predicted = 0
    total_support = 0
    for label in ENTITY_LABELS:
        total_correct += correct_by_label[label]
        total_predicted += predicted_by_label[label]
        total_support += true_by_label[label]

    precision = safe_divide(total_correct, total_predicted)
    recall = safe_divide(total_correct, total_support)
    if f1_values:
        macro_f1 = sum(f1_values) / len(f1_values)
    else:
        macro_f1 = 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "micro_f1": round(f1_score(precision, recall), 4),
        "macro_f1": round(macro_f1, 4),
        "per_label": per_label,
    }
