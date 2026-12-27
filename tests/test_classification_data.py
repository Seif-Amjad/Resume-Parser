"""Tests for the category dataset pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from resumind.classification.data import (
    check_no_leakage,
    clean_text,
    dataset_summary,
    load_raw_dataset,
    load_split,
    make_split,
    normalize_text_key,
    prepare_frame,
    save_split,
    sha256_file,
    split_metadata,
    splits_from_metadata,
    write_processed,
)
from resumind.classification.labels import load_labels, save_labels


def make_raw(rows_per_label: int = 20, labels: tuple[str, ...] = ("HR", "SALES", "ENGINEERING")) -> pd.DataFrame:
    """Small dataset with unique text per row and enough rows for stratification."""
    records = []
    for label in labels:
        for index in range(rows_per_label):
            records.append(
                {
                    "ID": f"{label}-{index}",
                    "Resume_str": f"<p>Resume {label} {index}</p> Python, SQL and teamwork.",
                    "Category": label,
                }
            )
    return pd.DataFrame(records)


def to_loaded(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": raw["ID"].astype(str),
            "text": raw["Resume_str"],
            "label": raw["Category"],
        }
    )


def make_clean(rows_per_label: int = 20) -> pd.DataFrame:
    return prepare_frame(to_loaded(make_raw(rows_per_label)))


# --- text cleaning -------------------------------------------------------------


def test_clean_text_removes_html_urls_and_extra_whitespace():
    raw = "<p>Hello&nbsp;world</p> https://example.com  Python\r\nSQL"
    assert clean_text(raw) == "Hello world Python SQL"


def test_clean_text_keeps_skills_and_punctuation():
    assert clean_text("C++ and C# and .NET") == "C++ and C# and .NET"


@pytest.mark.parametrize("value", [None, float("nan"), ""])
def test_clean_text_handles_missing_values(value):
    assert clean_text(value) == ""


def test_normalize_text_key_ignores_case_and_punctuation():
    assert normalize_text_key("Python, SQL!") == normalize_text_key("python sql")


# --- loading -------------------------------------------------------------------


def test_load_raw_dataset_prefers_resume_str(tmp_path):
    path = tmp_path / "Resume.csv"
    pd.DataFrame(
        {
            "ID": ["1"],
            "Resume_str": ["String text"],
            "Resume_html": ["<p>HTML text</p>"],
            "Category": ["HR"],
        }
    ).to_csv(path, index=False)

    frame = load_raw_dataset(path)

    assert list(frame.columns) == ["id", "text", "label"]
    assert frame.loc[0, "id"] == "1"
    assert frame.loc[0, "text"] == "String text"
    assert frame.loc[0, "label"] == "HR"


def test_load_raw_dataset_rejects_unknown_resume_column(tmp_path):
    path = tmp_path / "Resume.csv"
    pd.DataFrame({"ID": ["1"], "Resume": ["Plain text"], "Category": ["HR"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Resume_str"):
        load_raw_dataset(path)


def test_load_raw_dataset_falls_back_to_html_column(tmp_path):
    path = tmp_path / "Resume.csv"
    pd.DataFrame({"ID": ["1"], "Resume_html": ["<p>HTML text</p>"], "Category": ["HR"]}).to_csv(
        path, index=False
    )

    assert load_raw_dataset(path).loc[0, "text"] == "<p>HTML text</p>"


def test_load_raw_dataset_rejects_missing_label(tmp_path):
    path = tmp_path / "Resume.csv"
    pd.DataFrame({"ID": ["1"], "Resume_str": ["Text"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Category"):
        load_raw_dataset(path)


def test_load_raw_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_category_data"):
        load_raw_dataset(tmp_path / "missing.csv")


# --- cleaning and duplicate removal -------------------------------------------


def test_prepare_frame_removes_duplicate_texts():
    raw = pd.DataFrame(
        {
            "id": ["a", "b"],
            "text": ["Python, SQL!", "python sql"],
            "label": ["HR", "HR"],
        }
    )

    clean = prepare_frame(raw)

    assert len(clean) == 1
    assert clean.loc[0, "id"] == "a"


def test_prepare_frame_removes_duplicate_ids():
    raw = pd.DataFrame({"id": ["a", "a"], "text": ["Python", "SQL"], "label": ["HR", "HR"]})

    clean = prepare_frame(raw)

    assert len(clean) == 1
    assert clean.loc[0, "text"] == "Python"


def test_prepare_frame_drops_empty_rows():
    raw = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text": ["", "   ", "Python"],
            "label": ["HR", "HR", "SALES"],
        }
    )

    assert list(prepare_frame(raw)["id"]) == ["c"]


def test_prepare_frame_fills_missing_ids():
    raw = pd.DataFrame({"id": [None, "b"], "text": ["Python", "SQL"], "label": ["HR", "SALES"]})

    clean = prepare_frame(raw)

    assert clean.loc[0, "id"] == "row-0"
    assert clean.loc[1, "id"] == "b"


def test_prepare_frame_drops_null_labels_instead_of_stringifying():
    raw = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text": ["Python", "SQL", "Java"],
            "label": [None, float("nan"), "ENGINEERING"],
        }
    )

    clean = prepare_frame(raw)

    assert list(clean["id"]) == ["c"]
    assert list(clean["label"]) == ["ENGINEERING"]


def test_load_raw_dataset_preserves_missing_ids_for_prepare_frame(tmp_path):
    path = tmp_path / "Resume.csv"
    pd.DataFrame(
        {
            "ID": [None, "42"],
            "Resume_str": ["Python developer", "Sales executive"],
            "Category": ["ENGINEERING", "SALES"],
        }
    ).to_csv(path, index=False)

    clean = prepare_frame(load_raw_dataset(path))

    assert list(clean["id"]) == ["row-0", "42"]


# --- splitting -----------------------------------------------------------------


def test_make_split_sizes_and_labels():
    frame = make_clean(rows_per_label=20)

    train, validation, test = make_split(frame)

    assert len(train) == 48
    assert len(validation) == 6
    assert len(test) == 6
    for part in (train, validation, test):
        assert set(part["label"]) == {"HR", "SALES", "ENGINEERING"}


def test_make_split_is_deterministic():
    frame = make_clean()
    first = make_split(frame)
    second = make_split(frame)

    for part_a, part_b in zip(first, second):
        assert list(part_a["id"]) == list(part_b["id"])


def test_make_split_rejects_tiny_categories():
    frame = pd.DataFrame(
        {"id": ["a", "b", "c"], "text": ["a", "b", "c"], "label": ["HR", "SALES", "ENGINEERING"]}
    )

    with pytest.raises(ValueError, match="at least two rows"):
        make_split(frame)


def test_check_no_leakage_passes_for_a_clean_split():
    check_no_leakage(*make_split(make_clean()))


def test_check_no_leakage_detects_shared_ids():
    train = pd.DataFrame({"id": ["a"], "text": ["Python"], "label": ["HR"]})
    validation = pd.DataFrame({"id": ["a"], "text": ["SQL"], "label": ["HR"]})
    test = pd.DataFrame(columns=["id", "text", "label"])

    with pytest.raises(ValueError, match="shared IDs"):
        check_no_leakage(train, validation, test)


def test_check_no_leakage_detects_shared_texts():
    train = pd.DataFrame({"id": ["a"], "text": ["Python SQL"], "label": ["HR"]})
    validation = pd.DataFrame({"id": ["b"], "text": ["python sql!"], "label": ["HR"]})
    test = pd.DataFrame(columns=["id", "text", "label"])

    with pytest.raises(ValueError, match="shared texts"):
        check_no_leakage(train, validation, test)


# --- split metadata ------------------------------------------------------------


def test_split_metadata_round_trip():
    frame = make_clean()
    train, validation, test = make_split(frame)
    record = split_metadata(frame, train, validation, test, "abc123", "Resume.csv")

    payload = json.loads(json.dumps(record))
    assert payload["dataset_sha256"] == "abc123"
    assert payload["rows"]["total"] == len(frame)
    assert payload["labels"] == ["ENGINEERING", "HR", "SALES"]
    assert len(payload["train_ids"]) + len(payload["validation_ids"]) + len(payload["test_ids"]) == len(frame)


def test_save_and_load_split(tmp_path):
    frame = make_clean()
    train, validation, test = make_split(frame)
    record = split_metadata(frame, train, validation, test, "abc123", "Resume.csv")
    path = tmp_path / "split.json"

    save_split(record, path)
    loaded = load_split(path)
    rebuilt = splits_from_metadata(frame, loaded, "abc123")

    for name, part in zip(("train", "validation", "test"), rebuilt):
        assert list(part["id"]) == record[f"{name}_ids"]


def test_splits_from_metadata_rejects_wrong_hash():
    frame = make_clean()
    train, validation, test = make_split(frame)
    record = split_metadata(frame, train, validation, test, "abc123", "Resume.csv")

    with pytest.raises(ValueError, match="different dataset version"):
        splits_from_metadata(frame, record, "different")


def test_splits_from_metadata_rejects_missing_ids():
    frame = make_clean()
    train, validation, test = make_split(frame)
    record = split_metadata(frame, train, validation, test, "abc123", "Resume.csv")
    record["test_ids"] = record["test_ids"] + ["missing-id"]

    with pytest.raises(ValueError, match="missing IDs"):
        splits_from_metadata(frame, record, "abc123")


def test_splits_from_metadata_rejects_missing_hash():
    frame = make_clean()
    train, validation, test = make_split(frame)
    record = split_metadata(frame, train, validation, test, "abc123", "Resume.csv")
    del record["dataset_sha256"]

    with pytest.raises(ValueError, match="dataset_sha256"):
        splits_from_metadata(frame, record)


# --- outputs -------------------------------------------------------------------


def test_write_processed_writes_csv_files(tmp_path):
    train, validation, test = make_split(make_clean())

    out_dir = write_processed(train, validation, test, tmp_path / "processed")

    for name in ("train", "validation", "test"):
        path = out_dir / f"{name}.csv"
        assert path.exists()
        assert list(pd.read_csv(path).columns) == ["id", "text", "label"]


def test_dataset_summary_counts_removed_rows():
    raw = make_raw(rows_per_label=10)
    frame = prepare_frame(to_loaded(raw))
    train, validation, test = make_split(frame)

    summary = dataset_summary(len(raw), frame, train, validation, test)

    assert summary["rows_raw"] == 30
    assert summary["rows_clean"] == 30
    assert summary["rows_removed"] == 0
    assert summary["split_sizes"] == {"train": 24, "validation": 3, "test": 3}
    assert summary["text_length"]["min"] > 0
    assert summary["word_count"]["min"] > 0
    assert summary["word_count"]["share_over_350_words"] == 0.0


def test_sha256_file(tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(b"abc")

    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


# --- labels --------------------------------------------------------------------


def test_labels_round_trip(tmp_path):
    path = tmp_path / "labels.json"

    save_labels(["SALES", "HR", "HR"], path, dataset_sha256="abc123")
    labels = load_labels(path)

    assert labels == ["HR", "SALES"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["dataset_sha256"] == "abc123"


def test_labels_reject_empty_list(tmp_path):
    with pytest.raises(ValueError, match="empty label"):
        save_labels([], tmp_path / "labels.json")
