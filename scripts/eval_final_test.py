"""Final results on the fit test split: fit labels and ranking.

Run once, from the repository root, when every choice has been made on validation:
    python scripts/eval_final_test.py

Everything is fixed before this script: the models, the learned weights, the
mpnet cut-offs (tuned on train) and the default scorer (picked on validation).
Nothing may be changed because of these results.

Saves results/final_test.json.
"""

import json
from pathlib import Path

import pandas as pd
import torch
from eval_cross_encoder import mpnet_cutoffs, mpnet_labels
from eval_ranking import GRADED, KS, LENIENT, STRICT, print_section, scorers
from learn_weights import job_ids, matching_scores, semantic_scores

from resumind.model_loading import load_ner_predictor
from resumind.ranking.cross_encoder import (
    DEFAULT_MODEL_DIR,
    chunked_probabilities,
    load_model,
    mask_resumes,
    probabilities_to_labels,
)
from resumind.ranking.metrics import (
    bootstrap_macro_f1_difference,
    bootstrap_mean_difference,
    fit_metrics,
    ranking_metrics,
)
from resumind.ranking.scoring import DEFAULT_SCORER, HAND_WEIGHTS, LEARNED_WEIGHTS, combine, fit_score
from resumind.schema import FIT_LABELS

DATA_DIR = Path("data/processed/fit")
RESULTS_FILE = Path("results/final_test.json")  # committed

# The default scorer (A) against the others (B).
COMPARED_WITH = ["random", "skills only", "fit only", "learned weights", "hand-set weights"]


def score_table(raw, masked, probabilities):
    """One row per pair with the four scores and the two combined scores."""
    semantic = semantic_scores(masked)
    skills, experience = matching_scores(raw)

    rows = []
    for i in range(len(raw)):
        by_label = dict(zip(FIT_LABELS, probabilities[i]))
        row = {
            "semantic": semantic[i],
            "fit": float(fit_score(by_label)),
            "skills": skills[i],
            "experience": experience[i],
        }
        row["learned_score"] = combine(row, LEARNED_WEIGHTS)
        row["hand_score"] = combine(row, HAND_WEIGHTS)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(split):
    """Fit-label and ranking results for one split of the fit dataset."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = pd.read_parquet(DATA_DIR / f"{split}.parquet")
    labels = list(raw["label"])
    jobs = list(raw["job_description"])

    print("Masking resumes ...")
    ner_predictor = load_ner_predictor()
    if ner_predictor is None:
        raise SystemExit("models/bilstm_crf/model.pt not found: run scripts/train_bilstm_crf.py first")
    masked = mask_resumes(raw, ner_predictor)

    print("Fit labels ...")
    tokenizer, model = load_model(DEFAULT_MODEL_DIR)
    model.to(device)
    probabilities = chunked_probabilities(model, tokenizer, masked)
    predicted = probabilities_to_labels(probabilities)
    low, high = mpnet_cutoffs()
    baseline = mpnet_labels(raw, low, high)

    print("Ranking ...")
    results = {}
    for name, values in scorers(score_table(raw, masked, probabilities)).items():
        results[name] = ranking_metrics(job_ids(raw), labels, values, KS)
    print_section("Ranking", STRICT + GRADED, results)
    print_section("Ranking, lenient", LENIENT, results)

    metrics = {}
    for name, result in results.items():
        metrics[name] = result["metrics"]

    default = f"{DEFAULT_SCORER} only"
    comparisons = {}
    for other in COMPARED_WITH:
        comparisons[f"{default} (A) vs {other} (B), NDCG@10"] = bootstrap_mean_difference(
            results[default]["per_job"]["NDCG@10"], results[other]["per_job"]["NDCG@10"]
        )

    return {
        "split": f"{split} ({len(raw)} rows, {len(set(jobs))} job descriptions)",
        "default_scorer": DEFAULT_SCORER,
        "fit_labels": {
            "cross-encoder, chunked": fit_metrics(labels, predicted),
            "mpnet bi-encoder (baseline)": fit_metrics(labels, baseline),
        },
        "fit_labels_bootstrap": bootstrap_macro_f1_difference(labels, predicted, baseline, jobs),
        "ranking": metrics,
        "job_descriptions_skipped": results[default]["skipped"],
        "ranking_bootstrap": comparisons,
    }


def main():
    report = evaluate("test")
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["fit_labels"], indent=2))
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
