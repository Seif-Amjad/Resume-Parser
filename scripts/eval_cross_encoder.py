"""Evaluate the fine-tuned cross-encoder on validation and compare it with the mpnet baseline.

Run from the repository root, after train_cross_encoder.py and eval_bi_encoder.py:
    python scripts/eval_cross_encoder.py

Compares, on validation:
  - cross-encoder, truncated: reads the first 512 tokens of job + resume (as in training)
  - cross-encoder, chunked: scores the job against each 150-word piece of the resume, then averages
  - mpnet bi-encoder baseline, with the cut-offs tuned on train in step 7
and uses a bootstrap over job descriptions to check whether the differences are real.
The test split is not used here: it is used once, at the end.
"""

import json
from pathlib import Path

import pandas as pd
import torch

from resumind.model_loading import load_ner_predictor
from resumind.ranking.cross_encoder import (
    DEFAULT_MODEL_DIR,
    RESUME_WORDS_PER_CHUNK,
    chunked_probabilities,
    expand_to_chunks,
    load_model,
    mask_resumes,
    predict_probabilities,
    probabilities_to_labels,
)
from resumind.ranking.metrics import bootstrap_macro_f1_difference, fit_metrics
from resumind.ranking.semantic import COMPARISON_MODEL, embed_text, similarity
from resumind.ranking.semantic import load_model as load_semantic_model
from resumind.ranking.thresholds import scores_to_labels

DATA_DIR = Path("data/processed/fit")
MODEL_DIR = Path(DEFAULT_MODEL_DIR)
BI_ENCODER_RESULTS = Path("results/bi_encoder.json")
RESULTS_FILE = Path("results/cross_encoder.json")  # committed


def mpnet_cutoffs():
    """The mpnet cut-offs tuned on train in step 7."""
    report = json.loads(BI_ENCODER_RESULTS.read_text(encoding="utf-8"))
    for result in report["results"]:
        if result["model"] == COMPARISON_MODEL:
            return result["low_cutoff"], result["high_cutoff"]
    raise ValueError(f"No {COMPARISON_MODEL} result in {BI_ENCODER_RESULTS}")


def mpnet_labels(validation, low, high):
    """mpnet baseline labels for each validation row (raw text, as in step 7)."""
    model = load_semantic_model(COMPARISON_MODEL)
    vectors = {}
    scores = []
    for resume, job in zip(validation["resume"], validation["job_description"]):
        for text in (resume, job):
            if text not in vectors:
                vectors[text] = embed_text(text, model)
        scores.append(similarity(vectors[job], vectors[resume]))
    return scores_to_labels(scores, low, high)


def print_results(metrics, comparisons):
    print()
    print(f"{'model (validation)':32} {'accuracy':>9} {'macro-F1':>9} {'F1 Good':>8}")
    for name, result in metrics.items():
        print(f"{name:32} {result['accuracy']:>9.3f} {result['macro_f1']:>9.3f} {result['f1_per_label']['Good Fit']:>8.3f}")

    print()
    print("Bootstrap over job descriptions (A minus B, macro-F1):")
    for name, result in comparisons.items():
        print(f"  {name:40} {result['mean_difference']:+.3f}  95% interval [{result['ci_low']:+.3f}, "
              f"{result['ci_high']:+.3f}]  A wins {result['a_wins_share']:.0%} of rounds")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    validation_raw = pd.read_parquet(DATA_DIR / "validation.parquet")
    print("Masking resumes ...")
    ner_predictor = load_ner_predictor()
    if ner_predictor is None:
        raise SystemExit("models/bilstm_crf/model.pt not found: run scripts/train_bilstm_crf.py first")
    validation = mask_resumes(validation_raw, ner_predictor)
    true_labels = list(validation["label"])

    tokenizer, model = load_model(MODEL_DIR)
    model.to(device)

    print("Cross-encoder, truncated ...")
    truncated = probabilities_to_labels(predict_probabilities(model, tokenizer, validation))

    pieces = expand_to_chunks(validation)
    print(f"Cross-encoder, chunked ({len(pieces)} pieces, {len(pieces) / len(validation):.1f} per resume on average) ...")
    chunked = probabilities_to_labels(chunked_probabilities(model, tokenizer, validation))

    print("mpnet baseline ...")
    low, high = mpnet_cutoffs()
    baseline = mpnet_labels(validation_raw, low, high)

    metrics = {
        "cross-encoder, truncated": fit_metrics(true_labels, truncated),
        "cross-encoder, chunked": fit_metrics(true_labels, chunked),
        "mpnet bi-encoder (baseline)": fit_metrics(true_labels, baseline),
    }

    groups = list(validation["job_description"])
    comparisons = {
        "truncated (A) vs mpnet (B)": bootstrap_macro_f1_difference(true_labels, truncated, baseline, groups),
        "chunked (A) vs mpnet (B)": bootstrap_macro_f1_difference(true_labels, chunked, baseline, groups),
        "chunked (A) vs truncated (B)": bootstrap_macro_f1_difference(true_labels, chunked, truncated, groups),
    }

    report = {
        "split": f"validation ({len(validation)} rows)",
        "model_dir": str(MODEL_DIR),
        "resume_words_per_chunk": RESUME_WORDS_PER_CHUNK,
        "note": "The cross-encoder's best epoch was chosen on validation, so its validation scores are "
                "slightly optimistic; the mpnet cut-offs were tuned on train.",
        "metrics": metrics,
        "bootstrap": comparisons,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_results(metrics, comparisons)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
