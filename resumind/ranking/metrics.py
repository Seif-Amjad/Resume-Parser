"""Metrics for the three fit labels (No Fit, Potential Fit, Good Fit)."""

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
