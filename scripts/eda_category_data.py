"""Generate exploratory data analysis (EDA) charts and stats for the category dataset.

Run from the repository root:

    python scripts/eda_category_data.py

Reads ``data/raw/resume-dataset/Resume.csv`` and ``data/splits/category_split.json``,
writes ``reports/classification/eda_detailed.json`` and three publication-ready
charts under ``reports/classification/figures/``:

- ``eda_category_distribution.png``: stacked train/validation/test counts per category
- ``eda_text_length_distribution.png``: word-count & DistilBERT token-count histograms
- ``eda_split_balance.png``: stratified 80/10/10 split percentages per category
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resumind.classification.data import (
    DEFAULT_RAW_PATH,
    DEFAULT_SPLIT_PATH,
    load_raw_dataset,
    load_split,
    prepare_frame,
    sha256_file,
    splits_from_metadata,
    write_json,
)

DEFAULT_FIGURES_DIR = Path("reports/classification/figures")
DEFAULT_SUMMARY_PATH = Path("reports/classification/eda_detailed.json")
DISTILBERT_MAX_CONTENT_TOKENS = 510


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Estimate token lengths as words * 1.5 instead of loading DistilBERT tokenizer.",
    )
    return parser.parse_args(argv)


def _load_token_counts(texts: list[str], skip_tokenizer: bool) -> tuple[np.ndarray, str]:
    """Count exact DistilBERT WordPiece tokens, or fall back to 1.5x word estimate."""
    if not skip_tokenizer:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                verbose=False,
            )
            counts = np.array([len(ids) for ids in encoded["input_ids"]], dtype=int)
            return counts, "distilbert-base-uncased (exact WordPiece tokens)"
        except Exception as exc:
            print(f"Warning: tokenizer unavailable ({exc}); using 1.5x word estimate.")

    word_counts = np.array([len(text.split()) for text in texts], dtype=float)
    return np.round(word_counts * 1.5).astype(int), "estimated (word_count * 1.5)"


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": int(values.min()),
        "p10": round(float(np.percentile(values, 10)), 1),
        "median": round(float(np.median(values)), 1),
        "mean": round(float(values.mean()), 1),
        "p90": round(float(np.percentile(values, 90)), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
        "max": int(values.max()),
    }


def plot_category_distribution(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    out_path: Path,
) -> None:
    train_counts = train["label"].value_counts()
    val_counts = validation["label"].value_counts()
    test_counts = test["label"].value_counts()

    labels = (
        (train_counts.add(val_counts, fill_value=0).add(test_counts, fill_value=0))
        .sort_values(ascending=True)
        .index.tolist()
    )
    t_vals = np.array([int(train_counts.get(lbl, 0)) for lbl in labels])
    v_vals = np.array([int(val_counts.get(lbl, 0)) for lbl in labels])
    e_vals = np.array([int(test_counts.get(lbl, 0)) for lbl in labels])
    totals = t_vals + v_vals + e_vals

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    y = np.arange(len(labels))
    ax.barh(y, t_vals, color="#2563EB", label="Train (80%)")
    ax.barh(y, v_vals, left=t_vals, color="#F59E0B", label="Validation (10%)")
    ax.barh(y, e_vals, left=t_vals + v_vals, color="#10B981", label="Test (10%)")

    mean_total = totals.mean()
    ax.axvline(mean_total, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Mean ({mean_total:.1f})")

    for i, total in enumerate(totals):
        ax.text(total + 1.5, i, str(total), va="center", fontsize=8.5, color="#1F2937")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Number of Resumes", fontsize=10)
    ax.set_title("Resume Category Distribution Across Stratified Splits (n = 2,481)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, totals.max() + 14)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_text_lengths(
    word_counts: np.ndarray,
    token_counts: np.ndarray,
    token_method: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Word count histogram
    clipped_words = np.clip(word_counts, 0, np.percentile(word_counts, 99))
    axes[0].hist(clipped_words, bins=40, color="#3B82F6", edgecolor="white", alpha=0.9)
    axes[0].axvline(np.median(word_counts), color="#111827", linestyle="--", linewidth=1.4, label=f"Median: {np.median(word_counts):.0f}")
    axes[0].axvline(np.mean(word_counts), color="#DC2626", linestyle="-.", linewidth=1.4, label=f"Mean: {np.mean(word_counts):.0f}")
    axes[0].set_title("Resume Word Count (clipped at p99)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Words per Resume", fontsize=10)
    axes[0].set_ylabel("Number of Resumes", fontsize=10)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Token count histogram with 510 content token threshold (512 - [CLS]/[SEP])
    over_limit = (token_counts > DISTILBERT_MAX_CONTENT_TOKENS).mean() * 100
    clipped_tokens = np.clip(token_counts, 0, np.percentile(token_counts, 99))
    axes[1].hist(clipped_tokens, bins=40, color="#8B5CF6", edgecolor="white", alpha=0.9)
    axes[1].axvline(
        DISTILBERT_MAX_CONTENT_TOKENS,
        color="#DC2626",
        linestyle="--",
        linewidth=1.6,
        label=f"DistilBERT window (510 content tokens)\n{over_limit:.1f}% exceed limit",
    )
    axes[1].axvline(np.median(token_counts), color="#111827", linestyle=":", linewidth=1.4, label=f"Median: {np.median(token_counts):.0f}")
    axes[1].set_title(f"Token Length vs 512-Token Limit\n({token_method})", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Tokens per Resume", fontsize=10)
    axes[1].set_ylabel("Number of Resumes", fontsize=10)
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_split_balance(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    out_path: Path,
) -> None:
    labels = sorted(set(train["label"]) | set(validation["label"]) | set(test["label"]))
    train_counts = train["label"].value_counts()
    val_counts = validation["label"].value_counts()
    test_counts = test["label"].value_counts()

    t_pct, v_pct, e_pct = [], [], []
    for lbl in labels:
        tc = int(train_counts.get(lbl, 0))
        vc = int(val_counts.get(lbl, 0))
        ec = int(test_counts.get(lbl, 0))
        tot = tc + vc + ec
        t_pct.append(100 * tc / tot)
        v_pct.append(100 * vc / tot)
        e_pct.append(100 * ec / tot)

    t_arr = np.array(t_pct)
    v_arr = np.array(v_pct)
    e_arr = np.array(e_pct)

    fig, ax = plt.subplots(figsize=(10.5, 8.0))
    y = np.arange(len(labels))
    ax.barh(y, t_arr, color="#2563EB", label="Train")
    ax.barh(y, v_arr, left=t_arr, color="#F59E0B", label="Validation")
    ax.barh(y, e_arr, left=t_arr + v_arr, color="#10B981", label="Test")
    ax.axvline(80, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(90, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Share of Category (%)", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_title("Stratified Split Proportions per Category (Target: 80 / 10 / 10)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw = load_raw_dataset(args.raw_path)
    frame = prepare_frame(raw)
    dataset_sha256 = sha256_file(args.raw_path)
    split_record = load_split(args.split_path)
    train, validation, test = splits_from_metadata(frame, split_record, dataset_sha256)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    char_counts = frame["text"].str.len().to_numpy(dtype=int)
    word_counts = frame["text"].str.split().str.len().to_numpy(dtype=int)
    token_counts, token_method = _load_token_counts(
        frame["text"].tolist(), skip_tokenizer=args.skip_tokenizer
    )

    label_counts = frame["label"].value_counts().sort_index()
    max_label = str(label_counts.idxmax())
    min_label = str(label_counts.idxmin())

    # Estimate number of 512-token chunks (510 content tokens, stride 128 -> step 382)
    step = DISTILBERT_MAX_CONTENT_TOKENS - 128
    chunk_counts = np.maximum(
        1,
        1 + np.ceil(np.maximum(0, token_counts - DISTILBERT_MAX_CONTENT_TOKENS) / step).astype(int),
    )

    summary = {
        "dataset": split_record["dataset"],
        "dataset_sha256": dataset_sha256,
        "rows_raw": int(len(raw)),
        "rows_clean": int(len(frame)),
        "rows_removed": int(len(raw) - len(frame)),
        "num_categories": int(len(label_counts)),
        "split_sizes": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
        "class_imbalance": {
            "most_common": {"label": max_label, "count": int(label_counts.max())},
            "least_common": {"label": min_label, "count": int(label_counts.min())},
            "imbalance_ratio": round(float(label_counts.max() / label_counts.min()), 2),
        },
        "char_count": _quantiles(char_counts),
        "word_count": _quantiles(word_counts),
        "token_count": {
            "method": token_method,
            **_quantiles(token_counts),
            "share_over_510_tokens": round(
                float((token_counts > DISTILBERT_MAX_CONTENT_TOKENS).mean()), 4
            ),
            "count_over_510_tokens": int((token_counts > DISTILBERT_MAX_CONTENT_TOKENS).sum()),
            "estimated_chunks_per_resume_mean": round(float(chunk_counts.mean()), 2),
            "estimated_chunks_per_resume_max": int(chunk_counts.max()),
            "estimated_total_chunks": int(chunk_counts.sum()),
        },
        "label_counts": {str(label): int(count) for label, count in label_counts.items()},
        "figures": [
            (args.figures_dir / "eda_category_distribution.png").as_posix(),
            (args.figures_dir / "eda_text_length_distribution.png").as_posix(),
            (args.figures_dir / "eda_split_balance.png").as_posix(),
        ],
    }

    plot_category_distribution(
        train, validation, test, args.figures_dir / "eda_category_distribution.png"
    )
    plot_text_lengths(
        word_counts,
        token_counts,
        token_method,
        args.figures_dir / "eda_text_length_distribution.png",
    )
    plot_split_balance(train, validation, test, args.figures_dir / "eda_split_balance.png")
    write_json(summary, args.output_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
