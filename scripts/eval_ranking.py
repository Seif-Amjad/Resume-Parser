"""Compare the scorers with ranking metrics on validation: P@K, MRR and NDCG@K.

Run from the repository root, after learn_weights.py:
    python scripts/eval_ranking.py

Reads the scores saved by learn_weights.py, so no model is run here. For each
job description the resumes are sorted by a scorer, the metrics are computed,
then averaged over job descriptions.

Relevance:
  strict   (P@K, MRR)            Good Fit only
  lenient  (P@K, MRR, lenient)   Good Fit or Potential Fit
  graded   (NDCG@K)              Good Fit 2, Potential Fit 1, No Fit 0
A job description with nothing relevant is skipped for that metric.

Saves results/ranking.json. The test split is not used here: it is used once, at the end.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from resumind.ranking.metrics import bootstrap_mean_difference, ranking_metrics

SCORES_FILE = Path("data/processed/fit/validation_scores.parquet")  # written by learn_weights.py
RESULTS_FILE = Path("results/ranking.json")  # committed
KS = (5, 10)
SEED = 42

STRICT = ["P@5", "P@10", "MRR"]
GRADED = ["NDCG@5", "NDCG@10"]
LENIENT = ["P@5 (lenient)", "P@10 (lenient)", "MRR (lenient)"]

# Pairs to compare with the bootstrap (A, B), on these metrics.
COMPARISONS = [
    ("learned weights", "hand-set weights"),
    ("learned weights", "fit only"),
    ("learned weights", "semantic only"),
]
COMPARE_ON = ["P@10", "MRR", "NDCG@10"]


def scorers(scores):
    """Each scorer's score for every row."""
    random_scores = np.random.default_rng(SEED).random(len(scores))
    return {
        "learned weights": list(scores["learned_score"]),
        "hand-set weights": list(scores["hand_score"]),
        "fit only": list(scores["fit"]),
        "semantic only": list(scores["semantic"]),
        # Unknown skills (the job lists none) count as 0 here.
        "skills only": list(scores["skills"].fillna(0.0)),
        "random": list(random_scores),
    }


def print_section(title, names, results):
    print()
    print(title)
    print(f"  {'scorer':20}" + "".join(f"{name:>16}" for name in names))
    for scorer, result in results.items():
        row = f"  {scorer:20}"
        for name in names:
            row += f"{result['metrics'][name]:>16.3f}"
        print(row)


def main():
    scores = pd.read_parquet(SCORES_FILE)
    job_ids = list(scores["job_id"])
    labels = list(scores["label"])

    results = {}
    for name, values in scorers(scores).items():
        results[name] = ranking_metrics(job_ids, labels, values, KS)

    first = next(iter(results.values()))
    jobs = first["jobs"]
    skipped = {
        "strict (Good Fit only)": first["skipped"]["MRR"],
        "lenient (Good or Potential Fit)": first["skipped"]["MRR (lenient)"],
        "graded NDCG": first["skipped"]["NDCG@10"],
    }

    comparisons = {}
    for a, b in COMPARISONS:
        for metric in COMPARE_ON:
            comparisons[f"{a} (A) vs {b} (B), {metric}"] = bootstrap_mean_difference(
                results[a]["per_job"][metric], results[b]["per_job"][metric]
            )

    print(f"Validation: {len(scores)} pairs, {jobs} job descriptions")
    print("Job descriptions skipped (nothing relevant):")
    for name, count in skipped.items():
        print(f"  {name:32} {count}")

    print_section("STRICT: relevant = Good Fit only", STRICT, results)
    print_section("GRADED: NDCG with Good Fit 2, Potential Fit 1, No Fit 0", GRADED, results)
    print_section("LENIENT: relevant = Good Fit or Potential Fit", LENIENT, results)

    print()
    print("Bootstrap over job descriptions (A minus B):")
    for name, result in comparisons.items():
        print(f"  {name:55} {result['mean_difference']:+.3f}  95% interval [{result['ci_low']:+.3f}, "
              f"{result['ci_high']:+.3f}]  A wins {result['a_wins_share']:.0%}")

    metrics = {}
    for name, result in results.items():
        metrics[name] = result["metrics"]

    report = {
        "split": f"validation ({len(scores)} rows, {jobs} job descriptions)",
        "ks": list(KS),
        "relevance": {
            "strict": "Good Fit only (P@K, MRR)",
            "lenient": "Good Fit or Potential Fit (P@K, MRR, marked lenient)",
            "graded": "NDCG gains: Good Fit 2, Potential Fit 1, No Fit 0",
        },
        "job_descriptions_skipped": skipped,
        "note": "learned weights uses the held-out fold scores from learn_weights.py, so every job "
                "description is scored with weights that never saw it. Fit scores are slightly "
                "optimistic, as the cross-encoder's best epoch was chosen on validation.",
        "metrics": metrics,
        "bootstrap": comparisons,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
