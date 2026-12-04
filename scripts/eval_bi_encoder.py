"""Evaluate Sentence-BERT similarity as a baseline for the three fit labels.

Run from the repository root, after scripts/prepare_fit_data.py:
    python scripts/eval_bi_encoder.py

For each model: embed every distinct resume and job description once, score
each pair, tune the two label cut-offs on train, then report metrics on
validation. The test split is not used here: it is used once, at the end.
"""

import json
from pathlib import Path

import pandas as pd

from resumind.ranking.metrics import fit_metrics
from resumind.ranking.semantic import COMPARISON_MODEL, DEFAULT_MODEL, embed_text, load_model, similarity
from resumind.ranking.thresholds import scores_to_labels, tune_thresholds

DATA_DIR = Path("data/processed/fit")  # written by prepare_fit_data.py
RESULTS_FILE = Path("results/bi_encoder.json")  # committed
MODELS = [DEFAULT_MODEL, COMPARISON_MODEL]


def embed_unique_texts(frames, model):
    """Embed each distinct resume and job description once. Returns {text: vector}."""
    vectors = {}
    for df in frames:
        for column in ["resume", "job_description"]:
            for text in df[column]:
                if text not in vectors:
                    vectors[text] = embed_text(text, model)
    return vectors


def score_pairs(df, vectors):
    """Similarity score for each (resume, job description) row of df."""
    scores = []
    for resume, job in zip(df["resume"], df["job_description"]):
        scores.append(similarity(vectors[job], vectors[resume]))
    return scores


def evaluate_model(name, train, validation):
    """Tune cut-offs on train and report validation metrics for one model."""
    model = load_model(name)
    vectors = embed_unique_texts([train, validation], model)
    print(f"  embedded {len(vectors)} distinct texts")

    train_scores = score_pairs(train, vectors)
    low, high, train_macro_f1 = tune_thresholds(train_scores, list(train["label"]))

    validation_scores = score_pairs(validation, vectors)
    predicted = scores_to_labels(validation_scores, low, high)

    return {
        "model": name,
        "low_cutoff": round(low, 4),
        "high_cutoff": round(high, 4),
        "train_macro_f1": round(train_macro_f1, 4),
        "validation": fit_metrics(list(validation["label"]), predicted),
    }


def majority_baseline(validation):
    """Always guess the most common label (No Fit): the floor any model must beat."""
    predicted = ["No Fit"] * len(validation)
    return {"model": "always No Fit", "validation": fit_metrics(list(validation["label"]), predicted)}


def print_results(results):
    print()
    print(f"{'model':45} {'accuracy':>9} {'macro-F1':>9}")
    for result in results:
        metrics = result["validation"]
        print(f"{result['model']:45} {metrics['accuracy']:>9.3f} {metrics['macro_f1']:>9.3f}")

    print()
    print("Confusion matrices (rows = true, columns = predicted: No / Potential / Good):")
    for result in results:
        print(result["model"])
        for row in result["validation"]["confusion_matrix"]:
            print("   ", row)


def main():
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    validation = pd.read_parquet(DATA_DIR / "validation.parquet")

    results = [majority_baseline(validation)]
    for name in MODELS:
        print(f"Evaluating {name} ...")
        results.append(evaluate_model(name, train, validation))

    report = {
        "tuned_on": f"train ({len(train)} rows)",
        "reported_on": f"validation ({len(validation)} rows)",
        "results": results,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_results(results)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
