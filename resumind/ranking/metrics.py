"""Metrics for the three fit labels (No Fit, Potential Fit, Good Fit)."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from resumind.schema import FIT_LABELS


def fit_metrics(true_labels, predicted_labels):
    """Accuracy, macro-F1, F1 per label and the confusion matrix.

    Confusion matrix rows are the true labels and columns the predicted
    labels, both in FIT_LABELS order.
    """
    labels = list(FIT_LABELS)
    accuracy = accuracy_score(true_labels, predicted_labels)
    macro_f1 = f1_score(true_labels, predicted_labels, labels=labels, average="macro", zero_division=0)
    per_label = f1_score(true_labels, predicted_labels, labels=labels, average=None, zero_division=0)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)

    f1_per_label = {}
    for label, value in zip(labels, per_label):
        f1_per_label[label] = round(float(value), 4)

    return {
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "f1_per_label": f1_per_label,
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
    }


def bootstrap_macro_f1_difference(true_labels, predicted_a, predicted_b, groups, n_rounds=1000, seed=42):
    """How sure can we be that model A beats model B on macro-F1?

    Each round re-draws whole groups (job descriptions) with replacement,
    because pairs that share a job description are related, then computes
    macro-F1 for A and B on the drawn rows. Returns the average difference
    (A minus B), its 95% interval and the share of rounds where A wins.
    """
    rows_by_group = {}
    for i, group in enumerate(groups):
        if group not in rows_by_group:
            rows_by_group[group] = []
        rows_by_group[group].append(i)
    group_rows = list(rows_by_group.values())

    true_labels = np.array(true_labels)
    predicted_a = np.array(predicted_a)
    predicted_b = np.array(predicted_b)
    labels = list(FIT_LABELS)
    rng = np.random.default_rng(seed)

    differences = []
    for _ in range(n_rounds):
        rows = []
        for g in rng.integers(0, len(group_rows), size=len(group_rows)):
            rows.extend(group_rows[g])
        f1_a = f1_score(true_labels[rows], predicted_a[rows], labels=labels, average="macro", zero_division=0)
        f1_b = f1_score(true_labels[rows], predicted_b[rows], labels=labels, average="macro", zero_division=0)
        differences.append(f1_a - f1_b)

    differences = np.array(differences)
    return {
        "rounds": n_rounds,
        "groups": len(group_rows),
        "mean_difference": round(float(differences.mean()), 4),
        "ci_low": round(float(np.percentile(differences, 2.5)), 4),
        "ci_high": round(float(np.percentile(differences, 97.5)), 4),
        "a_wins_share": round(float((differences > 0).mean()), 3),
    }
