"""Turn similarity scores into the three fit labels with two cut-offs.

    score < low            -> No Fit
    low <= score < high    -> Potential Fit
    score >= high          -> Good Fit
"""

import numpy as np
from sklearn.metrics import f1_score

from resumind.schema import FIT_LABELS


def scores_to_labels(scores, low, high):
    """Fit label for each score, using the two cut-offs."""
    labels = []
    for score in scores:
        if score >= high:
            labels.append("Good Fit")
        elif score >= low:
            labels.append("Potential Fit")
        else:
            labels.append("No Fit")
    return labels


def candidate_cutoffs(scores, step=2):
    """Cut-offs to try: every step-th percentile of the scores (2nd, 4th, ... 98th), sorted, without repeats."""
    cutoffs = set()
    for value in np.percentile(scores, range(step, 100, step)):
        cutoffs.add(float(value))
    return sorted(cutoffs)


def tune_thresholds(scores, labels, step=2):
    """Try every pair of cut-offs (low < high) and return (low, high, macro_f1) for the best pair.

    A smaller step tries more cut-offs but is slower (each pair is one F1 calculation).
    """
    cutoffs = candidate_cutoffs(scores, step)
    best_low, best_high, best_f1 = cutoffs[0], cutoffs[-1], -1.0

    for i, low in enumerate(cutoffs):
        for high in cutoffs[i + 1:]:
            predicted = scores_to_labels(scores, low, high)
            macro_f1 = f1_score(labels, predicted, labels=list(FIT_LABELS), average="macro", zero_division=0)
            if macro_f1 > best_f1:
                best_low, best_high, best_f1 = low, high, float(macro_f1)

    return best_low, best_high, best_f1
