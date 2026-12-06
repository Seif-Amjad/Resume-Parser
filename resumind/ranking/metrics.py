"""Metrics for the three fit labels (No Fit, Potential Fit, Good Fit), and ranking metrics."""

import math

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from resumind.ranking.scoring import rank
from resumind.schema import FIT_LABELS

# Graded relevance for NDCG.
GRADES = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
STRICT_RELEVANT = ("Good Fit",)
LENIENT_RELEVANT = ("Good Fit", "Potential Fit")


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


# ---------------------------------------------------------------------------
# Ranking metrics. Each takes the candidates of one job description in ranked
# order (best first) and is then averaged over job descriptions.
# ---------------------------------------------------------------------------


def precision_at_k(relevant, k):
    """Share of the top k that are relevant (relevant: 1/0 per candidate, best first)."""
    return sum(relevant[:k]) / k


def reciprocal_rank(relevant):
    """1 / position of the first relevant candidate, or 0 if there is none."""
    for position, value in enumerate(relevant, start=1):
        if value:
            return 1 / position
    return 0.0


def dcg_at_k(gains, k):
    """Discounted cumulative gain: each gain divided by log2(position + 1)."""
    total = 0.0
    for position, gain in enumerate(gains[:k], start=1):
        total += gain / math.log2(position + 1)
    return total


def ndcg_at_k(gains, k):
    """DCG divided by the DCG of the best possible order, or None if nothing is relevant."""
    ideal = dcg_at_k(sorted(gains, reverse=True), k)
    if ideal == 0:
        return None
    return dcg_at_k(gains, k) / ideal


def ranked_labels_by_job(job_ids, labels, scores):
    """For each job description, its labels sorted by score, best first (row order breaks ties)."""
    rows_by_job = {}
    for row, job in enumerate(job_ids):
        if job not in rows_by_job:
            rows_by_job[job] = []
        rows_by_job[job].append(row)

    ranked = {}
    for job, rows in rows_by_job.items():
        job_scores = []
        for row in rows:
            job_scores.append(scores[row])
        ranked[job] = []
        for row, _ in rank(rows, job_scores):
            ranked[job].append(labels[row])
    return ranked


def relevance(labels, relevant_labels):
    """1 for each label counted as relevant, else 0."""
    values = []
    for label in labels:
        values.append(1 if label in relevant_labels else 0)
    return values


def job_metrics(labels, ks=(5, 10)):
    """All ranking metrics for one job description's labels in ranked order.

    A metric is None when the job has nothing relevant for it, so it is skipped.
    """
    metrics = {}
    for suffix, relevant_labels in (("", STRICT_RELEVANT), (" (lenient)", LENIENT_RELEVANT)):
        relevant = relevance(labels, relevant_labels)
        has_relevant = sum(relevant) > 0
        for k in ks:
            metrics[f"P@{k}{suffix}"] = precision_at_k(relevant, k) if has_relevant else None
        metrics[f"MRR{suffix}"] = reciprocal_rank(relevant) if has_relevant else None

    gains = []
    for label in labels:
        gains.append(GRADES[label])
    for k in ks:
        metrics[f"NDCG@{k}"] = ndcg_at_k(gains, k)
    return metrics


def ranking_metrics(job_ids, labels, scores, ks=(5, 10)):
    """Ranking metrics averaged over job descriptions.

    Returns the averages, how many job descriptions each metric skipped, and
    the per-job values (for the bootstrap). Which jobs are skipped depends only
    on the labels, so the per-job lists of two scorers line up.
    """
    per_job = {}
    for labels_in_order in ranked_labels_by_job(job_ids, labels, scores).values():
        for name, value in job_metrics(labels_in_order, ks).items():
            if name not in per_job:
                per_job[name] = []
            per_job[name].append(value)

    averages = {}
    skipped = {}
    kept = {}
    for name, values in per_job.items():
        kept[name] = []
        for value in values:
            if value is not None:
                kept[name].append(value)
        skipped[name] = len(values) - len(kept[name])
        averages[name] = round(sum(kept[name]) / len(kept[name]), 4) if kept[name] else None

    return {"jobs": len(set(job_ids)), "metrics": averages, "skipped": skipped, "per_job": kept}


def bootstrap_mean_difference(values_a, values_b, n_rounds=1000, seed=42):
    """Paired bootstrap over job descriptions: how sure are we that A's average beats B's?

    values_a[i] and values_b[i] are the two scorers' metric on job description i.
    """
    values_a = np.array(values_a)
    values_b = np.array(values_b)
    rng = np.random.default_rng(seed)

    differences = []
    for _ in range(n_rounds):
        rows = rng.integers(0, len(values_a), size=len(values_a))
        differences.append(values_a[rows].mean() - values_b[rows].mean())

    differences = np.array(differences)
    return {
        "rounds": n_rounds,
        "groups": len(values_a),
        "mean_difference": round(float(differences.mean()), 4),
        "ci_low": round(float(np.percentile(differences, 2.5)), 4),
        "ci_high": round(float(np.percentile(differences, 97.5)), 4),
        "a_wins_share": round(float((differences > 0).mean()), 3),
    }
