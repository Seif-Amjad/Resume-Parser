"""Prepare the category dataset: clean, split, save labels and EDA statistics.

Run from the repository root:

    python scripts/prepare_category_data.py

The split is reused when ``data/splits/category_split.json`` exists and its
dataset SHA-256 matches the raw CSV. To create a new split, delete that file.
"""

from __future__ import annotations

import json

from resumind.classification.data import (
    DEFAULT_EDA_PATH,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_PATH,
    DEFAULT_SEED,
    DEFAULT_SPLIT_PATH,
    check_no_leakage,
    dataset_summary,
    load_raw_dataset,
    load_split,
    make_split,
    prepare_frame,
    save_split,
    sha256_file,
    split_metadata,
    splits_from_metadata,
    write_json,
    write_processed,
)
from resumind.classification.labels import DEFAULT_LABELS_PATH, save_labels


def main() -> None:
    raw = load_raw_dataset(DEFAULT_RAW_PATH)
    frame = prepare_frame(raw)
    dataset_sha256 = sha256_file(DEFAULT_RAW_PATH)

    if DEFAULT_SPLIT_PATH.exists():
        record = load_split(DEFAULT_SPLIT_PATH)
        if record.get("dataset_sha256") != dataset_sha256:
            raise ValueError(
                "The saved split belongs to a different dataset version. "
                f"Delete {DEFAULT_SPLIT_PATH} and run this script again."
            )
        train, validation, test = splits_from_metadata(frame, record, dataset_sha256)
        print(f"Reusing saved split: {DEFAULT_SPLIT_PATH}")
    else:
        train, validation, test = make_split(frame, seed=DEFAULT_SEED)
        record = split_metadata(
            frame,
            train,
            validation,
            test,
            dataset_sha256=dataset_sha256,
            source_csv=DEFAULT_RAW_PATH,
            seed=DEFAULT_SEED,
        )
        save_split(record, DEFAULT_SPLIT_PATH)
        print(f"Created new split: {DEFAULT_SPLIT_PATH}")

    if sorted(frame["label"].astype(str).unique()) != record["labels"]:
        raise ValueError("The split labels do not match the current dataset labels")

    check_no_leakage(train, validation, test)
    write_processed(train, validation, test, DEFAULT_PROCESSED_DIR)
    save_labels(record["labels"], DEFAULT_LABELS_PATH, dataset_sha256)

    summary = dataset_summary(len(raw), frame, train, validation, test)
    write_json(summary, DEFAULT_EDA_PATH)

    print(json.dumps(summary, indent=2))
    print(f"Processed CSVs: {DEFAULT_PROCESSED_DIR}")
    print(f"Labels: {DEFAULT_LABELS_PATH}")
    print(f"EDA: {DEFAULT_EDA_PATH}")


if __name__ == "__main__":
    main()
