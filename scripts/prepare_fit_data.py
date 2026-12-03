"""Download the fit dataset, load (or make) the validation split and print statistics.

Run from the repository root:  python scripts/prepare_fit_data.py

The validation split comes from data/splits/fit_validation_indices.json, which is
committed so everyone uses the same rows. To make a new split, delete that file first.
"""

import json
from pathlib import Path

from resumind.ranking.data import (
    group_stats,
    load_fit_dataset,
    load_or_make_validation_split,
    overlap_report,
)

OUT_DIR = Path("data/processed/fit")  # git-ignored
SPLIT_FILE = Path("data/splits/fit_validation_indices.json")  # committed


def save_splits(train, validation, test):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT_DIR / "train.parquet")
    validation.to_parquet(OUT_DIR / "validation.parquet")
    test.to_parquet(OUT_DIR / "test.parquet")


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
    train, validation = load_or_make_validation_split(train, SPLIT_FILE)
    save_splits(train, validation, test)
    print_stats(train, validation, test)


if __name__ == "__main__":
    main()
