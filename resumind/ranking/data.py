"""Load the resume / job-description fit dataset and split it.

Dataset: cnamuangtoun/resume-job-description-fit on Hugging Face
(train 6,241 pairs, test 1,759 pairs, no validation split).
"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

HF_DATASET_ID = "cnamuangtoun/resume-job-description-fit"
# Fixed dataset version ("Upload 2 files", 25 Jul 2024), so saved row indices always point to the same rows.
DATASET_REVISION = "08978e21714984bb417547d2c0f9b477f5298163"
DEFAULT_SEED = 42
LABEL_TO_ID = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}


def prepare_frame(df):
    """Rename the columns to our names and add a numeric label_id column."""
    for column in ["resume_text", "job_description_text", "label"]:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    out = df.rename(columns={"resume_text": "resume", "job_description_text": "job_description"})
    out = out[["resume", "job_description", "label"]].copy()

    for label in out["label"].unique():
        if label not in LABEL_TO_ID:
            raise ValueError(f"Unknown label: {label}")

    out["label_id"] = out["label"].map(LABEL_TO_ID)
    return out.reset_index(drop=True)


def load_fit_dataset(cache_dir="data/raw"):
    """Download the dataset (cached in cache_dir) and return (train, test) DataFrames."""
    # Imported here so that `import resumind` (and CI) does not need the datasets library.
    from datasets import load_dataset

    raw = load_dataset(HF_DATASET_ID, revision=DATASET_REVISION, cache_dir=str(cache_dir))
    train = prepare_frame(raw["train"].to_pandas())
    test = prepare_frame(raw["test"].to_pandas())
    return train, test


def make_validation_split(train, seed=DEFAULT_SEED, n_folds=10):
    """Split train into (train, validation), about 1/n_folds of the rows going to validation.

    Stratified by label (same label mix in both parts) and grouped by job
    description (a job description is never in both parts).
    """
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = splitter.split(train, y=train["label_id"], groups=train["job_description"])

    # We only need the first fold: its test part becomes our validation set.
    train_idx, val_idx = next(folds)
    return train.iloc[train_idx], train.iloc[val_idx]


def load_or_make_validation_split(train, split_file):
    """Return (train, validation) using the saved indices in split_file, so everyone gets the same split.

    If split_file does not exist yet, make the split and save it. To make a new split, delete the file.
    """
    split_file = Path(split_file)
    if split_file.exists():
        info = json.loads(split_file.read_text(encoding="utf-8"))
        indices = info["validation_indices"]
        return train.drop(index=indices), train.loc[indices]

    new_train, validation = make_validation_split(train)
    save_validation_indices(validation, split_file)
    return new_train, validation


def save_validation_indices(validation, split_file):
    """Save which rows of the original train split went to validation."""
    info = {
        "dataset": HF_DATASET_ID,
        "revision": DATASET_REVISION,
        "source_split": "train",
        "seed": DEFAULT_SEED,
        "method": "StratifiedGroupKFold, 10 folds, first fold (stratified by label, grouped by job description)",
        "validation_indices": sorted(validation.index.tolist()),
    }
    split_file = Path(split_file)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def group_stats(df):
    """Count rows, labels and resumes per job description (one job description = one ranking query).

    A job description is "rankable" if it has 2+ resumes and at least one Good Fit.
    """
    resumes_per_jd = []
    jds_with_mixed_labels = 0
    rankable_jds = 0

    for _, group in df.groupby("job_description"):
        n_resumes = len(group)
        resumes_per_jd.append(n_resumes)
        if group["label"].nunique() > 1:
            jds_with_mixed_labels += 1
        if n_resumes >= 2 and "Good Fit" in group["label"].values:
            rankable_jds += 1

    label_counts = {}
    for label in LABEL_TO_ID:
        label_counts[label] = int((df["label"] == label).sum())

    return {
        "rows": len(df),
        "unique_resumes": df["resume"].nunique(),
        "unique_job_descriptions": len(resumes_per_jd),
        "label_counts": label_counts,
        "min_resumes_per_jd": min(resumes_per_jd),
        "median_resumes_per_jd": float(np.median(resumes_per_jd)),
        "max_resumes_per_jd": max(resumes_per_jd),
        "jds_with_mixed_labels": jds_with_mixed_labels,
        "rankable_jds": rankable_jds,
    }


def overlap_report(a, b):
    """Count job descriptions, resumes and (resume, job description) pairs found in both a and b."""
    pairs_a = set(zip(a["resume"], a["job_description"]))
    pairs_b = set(zip(b["resume"], b["job_description"]))
    return {
        "shared_job_descriptions": len(set(a["job_description"]) & set(b["job_description"])),
        "shared_resumes": len(set(a["resume"]) & set(b["resume"])),
        "shared_pairs": len(pairs_a & pairs_b),
    }
