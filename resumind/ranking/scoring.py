"""Combine the separate scores into one final score, and rank by it.

Each resume has up to four scores in [0, 1]:
    semantic    Sentence-BERT similarity
    fit         cross-encoder: P(Good Fit) + 0.5 * P(Potential Fit)
    skills      share of the job's skills the resume has (None if the job lists none)
    experience  candidate years / required years (None if unknown)

The final score is a weighted average of the known scores. An unknown
score's weight is shared out over the others, so nobody is punished for
something we cannot check.

The weights are either hand-set (HAND_WEIGHTS) or learned with logistic
regression (learn_weights), see scripts/learn_weights.py.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

COMPONENTS = ("semantic", "fit", "skills", "experience")

# Fit is the strongest signal, experience showed no signal in step 10.
HAND_WEIGHTS = {"semantic": 0.3, "fit": 0.5, "skills": 0.2, "experience": 0.0}

# final_weights in results/scoring_weights.json (scripts/learn_weights.py).
LEARNED_WEIGHTS = {"semantic": 0.3724, "fit": 0.5762, "skills": 0.0, "experience": 0.0514}

# The scorers screen() can rank with. "semantic" is the default: it had the
# best NDCG@10 on validation (results/ranking.json).
SCORERS = {
    "semantic": {"semantic": 1.0},
    "learned": LEARNED_WEIGHTS,
    "hand": HAND_WEIGHTS,
}
DEFAULT_SCORER = "semantic"


def fit_score(probabilities):
    """Expected fit in [0, 1]: Good Fit counts 1, Potential Fit 0.5, No Fit 0."""
    return probabilities["Good Fit"] + 0.5 * probabilities["Potential Fit"]


def combine(scores, weights):
    """Weighted average of the known scores (None or missing scores are skipped)."""
    total = 0.0
    weight_sum = 0.0
    for name, weight in weights.items():
        value = scores.get(name)
        if value is None or weight == 0:
            continue
        total += weight * value
        weight_sum += weight
    if weight_sum == 0:
        return 0.0
    return total / weight_sum


def normalise_weights(coefficients):
    """Clip coefficients to be non-negative and scale them to sum to 1.

    If every coefficient is negative or zero, all components get the same weight.
    """
    clipped = {}
    total = 0.0
    for name in COMPONENTS:
        clipped[name] = max(float(coefficients[name]), 0.0)
        total += clipped[name]

    weights = {}
    for name in COMPONENTS:
        if total == 0:
            weights[name] = 1 / len(COMPONENTS)
        else:
            weights[name] = round(clipped[name] / total, 4)
    return weights


def fill_unknown(rows):
    """Feature matrix from score dicts, unknown scores replaced by that column's average.

    Logistic regression needs a number in every cell; the average of the known
    values is a neutral guess.
    """
    averages = {}
    for name in COMPONENTS:
        known = []
        for row in rows:
            if row.get(name) is not None:
                known.append(row[name])
        if known:
            averages[name] = sum(known) / len(known)
        else:
            averages[name] = 0.0

    matrix = []
    for row in rows:
        values = []
        for name in COMPONENTS:
            if row.get(name) is None:
                values.append(averages[name])
            else:
                values.append(row[name])
        matrix.append(values)
    return np.array(matrix)


def learn_weights(rows, labels):
    """Learn how much each score predicts Good Fit, as weights for combine().

    Returns (weights, coefficients): the normalised weights and the raw
    logistic-regression coefficients.
    """
    features = fill_unknown(rows)
    target = []
    for label in labels:
        target.append(1 if label == "Good Fit" else 0)

    model = LogisticRegression(max_iter=1000)
    model.fit(features, target)

    coefficients = {}
    for name, value in zip(COMPONENTS, model.coef_[0]):
        coefficients[name] = round(float(value), 4)
    return normalise_weights(coefficients), coefficients


def _rank_key(item):
    # Best score first; resume_id breaks ties so the order is always the same.
    return (-item[1], item[0])


def rank(resume_ids, scores):
    """(resume_id, score) pairs sorted best first."""
    pairs = list(zip(resume_ids, scores))
    pairs.sort(key=_rank_key)
    return pairs


def top_k(resume_ids, scores, k):
    """The k best (resume_id, score) pairs."""
    return rank(resume_ids, scores)[:k]
