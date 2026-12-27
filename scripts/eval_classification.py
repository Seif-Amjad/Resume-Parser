"""Evaluate all trained category classifiers and generate reports + figures.

Run from the repository root:

    python scripts/eval_classification.py
    python scripts/eval_classification.py --include-test   # single final test pass

Evaluates whichever trained models exist locally among:

- ``tfidf_logreg``        (TF-IDF + Logistic Regression baseline)
- ``bigru_category``      (2-layer BiGRU neural sequence model)
- ``distilbert_category`` (fine-tuned DistilBERT with 512-token chunking)

Writes:

- ``reports/classification/<model>_<split>.json`` (per-model metrics)
- ``reports/classification/comparison_table.{csv,md}`` (side-by-side table)
- ``reports/classification/evaluation_summary.json``
- ``reports/classification/error_analysis.json`` (real misclassified examples)
- ``reports/classification/figures/cm_<model>_<split>.png``
- ``reports/classification/figures/model_comparison.png``
- ``reports/classification/figures/per_class_f1_comparison.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resumind.classification.api import (
    DEFAULT_BIGRU_DIR,
    DEFAULT_DISTILBERT_DIR,
    DEFAULT_RNN_DIR,
    DEFAULT_TFIDF_PATH,
    _artifact_exists,
)
from resumind.masking import mask_patterns
from resumind.classification.data import (
    DEFAULT_RAW_PATH,
    DEFAULT_SPLIT_PATH,
    check_no_leakage,
    load_raw_dataset,
    load_split,
    prepare_frame,
    sha256_file,
    splits_from_metadata,
    write_json,
)
from resumind.classification.labels import load_labels
from resumind.classification.metrics import classification_metrics

DEFAULT_OUT_DIR = Path("reports/classification")
DEFAULT_FIGURES_DIR = DEFAULT_OUT_DIR / "figures"

MODEL_DISPLAY_NAMES = {
    "tfidf_logreg": "TF-IDF + LogReg",
    "rnn_category": "RNN (2-layer, tanh)",
    "bigru_category": "BiGRU (2-layer)",
    "distilbert_category": "DistilBERT (chunked)",
}

# Scrub leading "First [Middle] Last Summary/Profile/Objective..." person names from public error snippets.
_LEADING_NAME_RE = re.compile(
    r"^\s*(?:[A-Z][a-z]{1,20}\s+){2,3}(?=(?:Summary|Professional\s+Summary|Profile|Objective|Experience|Education|Skills)\b)"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Run the single final pass on the held-out test split (249 resumes).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-errors-per-model", type=int, default=20)
    return parser.parse_args(argv)


def _predict_tfidf(texts: list[str], labels: list[str]) -> tuple[np.ndarray, list[str]]:
    from resumind.classification.baseline import load_model

    model = load_model(DEFAULT_TFIDF_PATH)
    model_labels = [str(label) for label in model.named_steps["clf"].classes_]
    probs_raw = model.predict_proba(texts)
    if model_labels != labels:
        col_index = {label: idx for idx, label in enumerate(model_labels)}
        probs = np.column_stack([probs_raw[:, col_index[label]] for label in labels])
    else:
        probs = np.asarray(probs_raw, dtype=np.float64)
    preds = [labels[int(idx)] for idx in probs.argmax(axis=1)]
    return probs, preds


def _predict_rnn_dir(model_dir: Path, texts: list[str], labels: list[str], batch_size: int) -> tuple[np.ndarray, list[str]]:
    import torch

    from resumind.classification.rnn import load_model, predict_batch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, model_labels, max_tokens = load_model(model_dir, map_location=device)
    probs, preds = predict_batch(
        model,
        vocab,
        texts,
        model_labels,
        max_tokens=max_tokens,
        batch_size=max(batch_size, 32),
        device=device,
    )
    if model_labels != labels:
        col_index = {label: idx for idx, label in enumerate(model_labels)}
        probs = np.column_stack([probs[:, col_index[label]] for label in labels])
        preds = [labels[int(idx)] for idx in probs.argmax(axis=1)]
    return probs, preds


def _predict_distilbert(texts: list[str], labels: list[str], batch_size: int) -> tuple[np.ndarray, list[str]]:
    from resumind.classification.distilbert import load_model, predict_batch, resolve_device

    device = resolve_device(None)
    model, tokenizer, model_labels = load_model(DEFAULT_DISTILBERT_DIR)
    probs, preds = predict_batch(
        model,
        tokenizer,
        texts,
        model_labels,
        batch_size=batch_size,
        device=device,
    )
    if model_labels != labels:
        col_index = {label: idx for idx, label in enumerate(model_labels)}
        probs = np.column_stack([probs[:, col_index[label]] for label in labels])
        preds = [labels[int(idx)] for idx in probs.argmax(axis=1)]
    return probs, preds


def available_models() -> list[str]:
    found = []
    if _artifact_exists("tfidf", DEFAULT_TFIDF_PATH):
        found.append("tfidf_logreg")
    if _artifact_exists("rnn", DEFAULT_RNN_DIR):
        found.append("rnn_category")
    if _artifact_exists("bigru", DEFAULT_BIGRU_DIR):
        found.append("bigru_category")
    if _artifact_exists("distilbert", DEFAULT_DISTILBERT_DIR):
        found.append("distilbert_category")
    return found


def _redact_snippet(text: str, max_chars: int = 280) -> str:
    """Mask contact/personal patterns and leading person names before saving public snippets."""
    cleaned = _LEADING_NAME_RE.sub("[NAME] ", mask_patterns(text))
    snippet = cleaned[:max_chars]
    if len(cleaned) > max_chars:
        snippet += "..."
    return snippet


def collect_errors(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    predictions: list[str],
    labels: list[str],
    *,
    limit: int = 20,
) -> dict:
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    errors: list[dict] = []
    for row_idx, row in frame.iterrows():
        gold = str(row["label"])
        pred = str(predictions[row_idx])
        if gold == pred:
            continue
        prob_row = probabilities[row_idx]
        pred_conf = float(prob_row[label_to_idx[pred]])
        gold_prob = float(prob_row[label_to_idx[gold]])
        snippet = _redact_snippet(str(row["text"]))
        errors.append(
            {
                "id": str(row["id"]),
                "true_label": gold,
                "predicted_label": pred,
                "predicted_confidence": round(pred_conf, 4),
                "true_label_probability": round(gold_prob, 4),
                "text_length_chars": int(len(str(row["text"]))),
                "snippet": snippet,
            }
        )

    # Sort by highest wrong confidence first (most instructive model failures).
    errors.sort(key=lambda item: (-item["predicted_confidence"], item["id"]))
    return {
        "total_errors": len(errors),
        "total_rows": int(len(frame)),
        "error_rate": round(len(errors) / len(frame), 4) if len(frame) else 0.0,
        "high_confidence_examples": errors[:limit],
    }


def plot_confusion_matrix(
    metrics: dict,
    title: str,
    out_path: Path,
) -> None:
    labels = metrics["confusion_matrix"]["labels"]
    matrix = np.array(metrics["confusion_matrix"]["matrix"], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(12.5, 11.0))
    im = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Row-Normalised Recall Share", fontsize=10)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Category", fontsize=10.5)
    ax.set_ylabel("True Category", fontsize=10.5)
    ax.set_title(
        f"{title}\nAccuracy: {metrics['accuracy']:.3f} | Macro-F1: {metrics['macro_f1']:.3f} | Weighted-F1: {metrics['weighted_f1']:.3f}",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )

    # Show raw integer counts inside non-zero cells for clarity.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = int(matrix[i, j])
            if count == 0:
                continue
            color = "white" if normalised[i, j] >= 0.55 else "#111827"
            ax.text(j, i, str(count), ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_model_comparison(rows: list[dict], split_name: str, out_path: Path) -> None:
    split_rows = [row for row in rows if row["split"] == split_name]
    if not split_rows:
        return

    names = [row["display_name"] for row in split_rows]
    metrics_keys = [
        ("accuracy", "Accuracy", "#2563EB"),
        ("macro_f1", "Macro-F1", "#10B981"),
        ("weighted_f1", "Weighted-F1", "#F59E0B"),
    ]
    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for offset_idx, (key, label, color) in enumerate(metrics_keys):
        values = [row[key] for row in split_rows]
        bars = ax.bar(x + (offset_idx - 1) * width, values, width=width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score", fontsize=10.5)
    ax.set_title(
        f"Category Classifier Comparison ({split_name.title()} Split)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_per_class_f1(
    per_model_metrics: dict[str, dict],
    labels: list[str],
    split_name: str,
    out_path: Path,
) -> None:
    if not per_model_metrics:
        return

    # Sort classes by best model F1 so weak classes stand out cleanly at the bottom.
    sort_key_model = list(per_model_metrics.keys())[-1]
    ordered_labels = sorted(
        labels,
        key=lambda lbl: per_model_metrics[sort_key_model]["per_class"][lbl]["f1"],
    )

    y = np.arange(len(ordered_labels))
    n_models = len(per_model_metrics)
    height = 0.78 / max(1, n_models)
    palette = {
        "tfidf_logreg": "#64748B",
        "rnn_category": "#8B5CF6",
        "bigru_category": "#F59E0B",
        "distilbert_category": "#2563EB",
    }

    fig, ax = plt.subplots(figsize=(11.0, 10.5))
    for idx, (model_key, metrics) in enumerate(per_model_metrics.items()):
        offset = (idx - (n_models - 1) / 2) * height
        vals = [metrics["per_class"][lbl]["f1"] for lbl in ordered_labels]
        ax.barh(
            y + offset,
            vals,
            height=height,
            label=MODEL_DISPLAY_NAMES.get(model_key, model_key),
            color=palette.get(model_key, "#10B981"),
        )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered_labels, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score", fontsize=10.5)
    ax.set_title(
        f"Per-Category F1 Comparison ({split_name.title()} Split)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_comparison_tables(rows: list[dict], out_dir: Path) -> None:
    fieldnames = [
        "model",
        "display_name",
        "split",
        "rows",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]
    csv_path = out_dir / "comparison_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})

    lines = [
        "# Category Classifier Comparison",
        "",
        "| Model | Split | Rows | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['display_name']} | {row['split']} | {row['rows']} | "
            f"{row['accuracy']:.4f} | {row['macro_precision']:.4f} | "
            f"{row['macro_recall']:.4f} | {row['macro_f1']:.4f} | {row['weighted_f1']:.4f} |"
        )
    lines.append("")
    (out_dir / "comparison_table.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models = available_models()
    if not models:
        raise RuntimeError(
            "No trained category models found locally. Run the training scripts first."
        )

    raw = load_raw_dataset(DEFAULT_RAW_PATH)
    frame = prepare_frame(raw)
    dataset_sha256 = sha256_file(DEFAULT_RAW_PATH)
    split_record = load_split(DEFAULT_SPLIT_PATH)
    train, validation, test = splits_from_metadata(frame, split_record, dataset_sha256)
    check_no_leakage(train, validation, test)
    labels = load_labels()

    splits_to_eval: list[tuple[str, pd.DataFrame]] = [("validation", validation)]
    if args.include_test:
        splits_to_eval.append(("test", test))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict] = []
    error_report: dict[str, dict] = {}
    metrics_by_split: dict[str, dict[str, dict]] = {}

    for split_name, split_frame in splits_to_eval:
        texts = split_frame["text"].tolist()
        gold = split_frame["label"].tolist()
        metrics_by_split[split_name] = {}
        error_report[split_name] = {}

        for model_key in models:
            if model_key == "tfidf_logreg":
                probs, preds = _predict_tfidf(texts, labels)
            elif model_key == "rnn_category":
                probs, preds = _predict_rnn_dir(DEFAULT_RNN_DIR, texts, labels, args.batch_size)
            elif model_key == "bigru_category":
                probs, preds = _predict_rnn_dir(DEFAULT_BIGRU_DIR, texts, labels, args.batch_size)
            elif model_key == "distilbert_category":
                probs, preds = _predict_distilbert(texts, labels, args.batch_size)
            else:
                raise ValueError(f"Unknown model key: {model_key}")

            metrics = classification_metrics(gold, preds, labels)
            metrics_by_split[split_name][model_key] = metrics

            if split_name == "test":
                write_json(metrics, args.out_dir / f"{model_key}_test.json")

            row = {
                "model": model_key,
                "display_name": MODEL_DISPLAY_NAMES[model_key],
                "split": split_name,
                "rows": metrics["rows"],
                "accuracy": round(metrics["accuracy"], 4),
                "macro_precision": round(metrics["macro_precision"], 4),
                "macro_recall": round(metrics["macro_recall"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "weighted_precision": round(metrics["weighted_precision"], 4),
                "weighted_recall": round(metrics["weighted_recall"], 4),
                "weighted_f1": round(metrics["weighted_f1"], 4),
            }
            comparison_rows.append(row)

            cm_path = args.figures_dir / f"cm_{model_key}_{split_name}.png"
            plot_confusion_matrix(
                metrics,
                f"{MODEL_DISPLAY_NAMES[model_key]} — {split_name.title()} Confusion Matrix",
                cm_path,
            )
            error_report[split_name][model_key] = collect_errors(
                split_frame,
                probs,
                preds,
                labels,
                limit=args.max_errors_per_model,
            )

    primary_split = "test" if args.include_test else "validation"
    plot_model_comparison(
        comparison_rows,
        primary_split,
        args.figures_dir / "model_comparison.png",
    )
    plot_per_class_f1(
        metrics_by_split[primary_split],
        labels,
        primary_split,
        args.figures_dir / "per_class_f1_comparison.png",
    )
    write_comparison_tables(comparison_rows, args.out_dir)
    write_json(error_report, args.out_dir / "error_analysis.json")

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_sha256": dataset_sha256,
        "split_file": DEFAULT_SPLIT_PATH.as_posix(),
        "models_evaluated": models,
        "splits_evaluated": [name for name, _ in splits_to_eval],
        "test_evaluated": bool(args.include_test),
        "comparison": comparison_rows,
        "top_confusions": {
            split_name: {
                model_key: m["top_confusions"][:5]
                for model_key, m in split_models.items()
            }
            for split_name, split_models in metrics_by_split.items()
        },
        "figures": sorted(p.as_posix() for p in args.figures_dir.glob("*.png")),
    }
    write_json(summary, args.out_dir / "evaluation_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
