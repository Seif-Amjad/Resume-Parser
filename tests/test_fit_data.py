"""Tests for the fit dataset loader and splits (resumind/ranking/data.py).

The fast tests use small made-up tables, so they run in CI without a
download. The slow test downloads the real dataset.
"""

import pandas as pd
import pytest

from resumind.ranking import data as fit_data
from resumind.ranking.data import (
    LABEL_TO_ID,
    group_stats,
    load_fit_dataset,
    make_validation_split,
    overlap_report,
    prepare_frame,
)
from resumind.schema import FIT_LABELS


def make_frame(resumes, jds, labels):
    """Build a raw table with the dataset's original column names."""
    return pd.DataFrame({"resume_text": resumes, "job_description_text": jds, "label": labels})


def make_toy_data(n_jds=20, resumes_per_jd=6):
    """Fake dataset where every job description has resumes of all three labels."""
    resumes = []
    jds = []
    labels = []
    for j in range(n_jds):
        for r in range(resumes_per_jd):
            resumes.append(f"resume {j}-{r}")
            jds.append(f"job {j}")
            labels.append(FIT_LABELS[r % 3])  # cycles No Fit, Potential Fit, Good Fit
    return prepare_frame(make_frame(resumes, jds, labels))


# --- prepare_frame -------------------------------------------------------------


def test_label_ids_follow_fit_labels_order():
    assert list(LABEL_TO_ID.keys()) == list(FIT_LABELS)
    assert list(LABEL_TO_ID.values()) == [0, 1, 2]


def test_prepare_frame_renames_and_maps_labels():
    df = prepare_frame(make_frame(["r1", "r2", "r3"], ["j", "j", "j"], ["No Fit", "Potential Fit", "Good Fit"]))
    assert list(df.columns) == ["resume", "job_description", "label", "label_id"]
    assert list(df["label_id"]) == [0, 1, 2]


def test_prepare_frame_rejects_unknown_label():
    with pytest.raises(ValueError):
        prepare_frame(make_frame(["r"], ["j"], ["Great Fit"]))


def test_prepare_frame_rejects_missing_column():
    raw = pd.DataFrame({"resume_text": ["r"], "label": ["No Fit"]})
    with pytest.raises(ValueError):
        prepare_frame(raw)


# --- make_validation_split -----------------------------------------------------


def test_split_is_deterministic():
    df = make_toy_data()
    _, val_a = make_validation_split(df, seed=7)
    _, val_b = make_validation_split(df, seed=7)
    assert list(val_a.index) == list(val_b.index)


def test_different_seed_gives_different_split():
    df = make_toy_data()
    _, val_a = make_validation_split(df, seed=1)
    _, val_b = make_validation_split(df, seed=2)
    assert list(val_a.index) != list(val_b.index)


def test_split_has_no_shared_job_descriptions():
    train, val = make_validation_split(make_toy_data())
    assert overlap_report(train, val)["shared_job_descriptions"] == 0


def test_split_covers_all_rows_once():
    df = make_toy_data()
    train, val = make_validation_split(df)
    all_rows = sorted(train.index.tolist() + val.index.tolist())
    assert all_rows == list(df.index)


def test_validation_keeps_all_labels():
    _, val = make_validation_split(make_toy_data())
    assert set(val["label"]) == set(FIT_LABELS)


def test_validation_is_about_one_tenth():
    df = make_toy_data()
    _, val = make_validation_split(df, n_folds=10)
    assert 0.05 <= len(val) / len(df) <= 0.15


# --- group_stats and overlap_report --------------------------------------------


def test_group_stats_counts_queries():
    raw = make_frame(
        resumes=["a", "b", "c", "d"],
        jds=["j1", "j1", "j2", "j3"],
        labels=["Good Fit", "No Fit", "Good Fit", "No Fit"],
    )
    stats = group_stats(prepare_frame(raw))
    assert stats["rows"] == 4
    assert stats["unique_job_descriptions"] == 3
    assert stats["min_resumes_per_jd"] == 1
    assert stats["median_resumes_per_jd"] == 1.0
    assert stats["max_resumes_per_jd"] == 2
    assert stats["jds_with_mixed_labels"] == 1
    assert stats["rankable_jds"] == 1  # only j1 has 2+ resumes and a Good Fit
    assert stats["label_counts"] == {"No Fit": 2, "Potential Fit": 0, "Good Fit": 2}


def test_overlap_report_counts_shared_items():
    a = prepare_frame(make_frame(["r1", "r2"], ["j1", "j2"], ["No Fit", "No Fit"]))
    b = prepare_frame(make_frame(["r1", "r3"], ["j1", "j1"], ["No Fit", "No Fit"]))
    report = overlap_report(a, b)
    assert report["shared_job_descriptions"] == 1
    assert report["shared_resumes"] == 1
    assert report["shared_pairs"] == 1


# --- saved split file (data/splits/fit_validation_indices.json) ----------------


def test_split_file_is_created_when_missing(tmp_path):
    df = make_toy_data()
    split_file = tmp_path / "split.json"
    _, val = fit_data.load_or_make_validation_split(df, split_file)
    _, expected_val = make_validation_split(df)
    assert split_file.exists()
    assert list(val.index) == list(expected_val.index)


def test_split_file_is_used_when_present(tmp_path):
    """The saved indices win over recomputing, so everyone gets the same split."""
    df = make_toy_data()
    split_file = tmp_path / "split.json"
    split_file.write_text('{"validation_indices": [0, 1, 2]}', encoding="utf-8")
    train, val = fit_data.load_or_make_validation_split(df, split_file)
    assert list(val.index) == [0, 1, 2]
    assert len(train) == len(df) - 3


def test_saved_split_loads_back_the_same(tmp_path):
    df = make_toy_data()
    split_file = tmp_path / "split.json"
    first_train, first_val = fit_data.load_or_make_validation_split(df, split_file)
    second_train, second_val = fit_data.load_or_make_validation_split(df, split_file)
    assert list(first_val.index) == list(second_val.index)
    assert list(first_train.index) == list(second_train.index)


# --- real dataset (downloads; skipped in CI) -----------------------------------


@pytest.mark.slow
def test_real_dataset_sizes(tmp_path):
    train, test = load_fit_dataset(cache_dir=tmp_path)
    # Real sizes (the Hugging Face page rounds them to 6.24k / 1.76k).
    assert len(train) == 6241
    assert len(test) == 1759
    assert set(train["label"]) == set(FIT_LABELS)
