"""Download the fit dataset, make the validation split and print statistics.

Run from the repository root:  python scripts/prepare_fit_data.py
"""

import json
from pathlib import Path

from resumind.ranking.data import (
    DEFAULT_SEED,
    HF_DATASET_ID,
    group_stats,
    load_fit_dataset,
    make_validation_split,
    overlap_report,
)

OUT_DIR = Path("data/processed/fit")  # git-ignored
SPLIT_FILE = Path("data/splits/fit_validation_indices.json")  # committed


def save_splits(train, validation, test):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT_DIR / "train.parquet")
    validation.to_parquet(OUT_DIR / "validation.parquet")
    test.to_parquet(OUT_DIR / "test.parquet")


def save_validation_indices(validation):
    """Save which rows of the original train split went to validation."""
    info = {
        "dataset": HF_DATASET_ID,
        "source_split": "train",
        "seed": DEFAULT_SEED,
        "method": "StratifiedGroupKFold, 10 folds, first fold (stratified by label, grouped by job description)",
        "validation_indices": sorted(validation.index.tolist()),
    }
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def print_stats(train, validation, test):
    report = {
        "train": group_stats(train),
        "validation": group_stats(validation),
        "test": group_stats(test),
        "overlap_train_validation": overlap_report(train, validation),
        "overlap_train_test": overlap_report(train, test),
    }
    print(json.dumps(report, indent=2))


def main():
    train, test = load_fit_dataset()
    train, validation = make_validation_split(train)
    save_splits(train, validation, test)
    save_validation_indices(validation)
    print_stats(train, validation, test)


if __name__ == "__main__":
    main()
