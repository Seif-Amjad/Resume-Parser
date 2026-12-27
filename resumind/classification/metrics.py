"""Classification metrics shared by the category models and scripts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def top_confusions(
    matrix: np.ndarray,
    labels: Sequence[str],
    limit: int = 10,
) -> list[dict[str, int | str]]:
    """Return the largest off-diagonal confusion-matrix cells, largest first."""
    pairs: list[dict[str, int | str]] = []
    for true_index, true_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            if true_index == predicted_index:
                continue
            count = int(matrix[true_index, predicted_index])
            if count:
                pairs.append(
                    {
                        "true": str(true_label),
                        "predicted": str(predicted_label),
                        "count": count,
                    }
                )

    pairs.sort(key=lambda row: (-int(row["count"]), str(row["true"]), str(row["predicted"])))
    return pairs[:limit]


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict:
    """Return accuracy, macro/weighted F1, per-class scores and a confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    label_names = [str(label) for label in labels]
    if not label_names:
        raise ValueError("labels must not be empty")

    true_labels = [str(label) for label in y_true]
    predicted_labels = [str(label) for label in y_pred]
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=label_names)

    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in label_names
    }

    return {
        "rows": len(true_labels),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": label_names,
            "matrix": matrix.astype(int).tolist(),
        },
        "top_confusions": top_confusions(matrix, label_names),
    }
