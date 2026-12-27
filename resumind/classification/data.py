"""Load, clean and split the Kaggle resume category dataset.

The raw dataset is ``snehaanbhawal/resume-dataset`` on Kaggle. It is not
committed; ``scripts/download_category_data.py`` fetches it into
``data/raw/``. The split is committed as a small JSON file so every run uses
exactly the same rows, and the dataset SHA-256 is stored next to it so a
different CSV cannot be used silently.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_HANDLE = "snehaanbhawal/resume-dataset"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_HANDLE}"

DEFAULT_RAW_PATH = Path("data/raw/resume-dataset/Resume.csv")
DEFAULT_SPLIT_PATH = Path("data/splits/category_split.json")
DEFAULT_PROCESSED_DIR = Path("data/processed/category")
DEFAULT_EDA_PATH = Path("reports/classification/eda.json")

DEFAULT_SEED = 42
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1

TEXT_COLUMNS = ("Resume_str", "Resume_html")
LABEL_COLUMN = "Category"
ID_COLUMN = "ID"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_DUPLICATE_KEY_RE = re.compile(r"[^a-z0-9]+")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_text(value: object) -> str:
    """Return readable resume text without HTML tags, URLs or extra whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""

    text = html.unescape(str(value))
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.replace("\x00", " ").replace("\u00a0", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_text_key(text: str) -> str:
    """Normalise text for duplicate checks, ignoring case and punctuation."""
    return _DUPLICATE_KEY_RE.sub(" ", text.lower()).strip()


def _text_column(frame: pd.DataFrame) -> str:
    for column in TEXT_COLUMNS:
        if column in frame.columns:
            return column
    raise ValueError(
        f"None of the resume text columns {TEXT_COLUMNS} were found; "
        f"available columns: {list(frame.columns)}"
    )


def load_raw_dataset(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the Kaggle CSV and return columns ``id``, ``text`` and ``label``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_category_data.py` first."
        )

    frame = pd.read_csv(path, dtype={ID_COLUMN: str})
    text_column = _text_column(frame)
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(
            f"Missing label column {LABEL_COLUMN!r}; available columns: {list(frame.columns)}"
        )

    if ID_COLUMN in frame.columns:
        ids = frame[ID_COLUMN].where(frame[ID_COLUMN].notna(), None)
    else:
        ids = pd.Series([f"row-{index}" for index in range(len(frame))], index=frame.index)

    return pd.DataFrame(
        {
            "id": ids.values,
            "text": frame[text_column].values,
            "label": frame[LABEL_COLUMN].values,
        }
    )


def prepare_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean text, drop empty rows and remove duplicate resumes.

    Duplicates are detected by ID and by a normalised text key. Removing them
    before splitting is what stops the same resume appearing in train and test.
    """
    missing = {"id", "text", "label"} - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = raw[["id", "text", "label"]].copy().reset_index(drop=True)
    # Drop null labels before stringifying so NaN/None never become literal "nan"/"None".
    frame = frame[frame["label"].notna()].copy()
    frame["id"] = frame["id"].where(frame["id"].notna(), "row-" + frame.index.astype(str))
    frame["id"] = frame["id"].astype(str).str.strip()
    frame["text"] = frame["text"].map(clean_text)
    frame["label"] = frame["label"].astype(str).str.strip()

    frame = frame[(frame["id"] != "") & (frame["text"] != "") & (frame["label"] != "")]

    key = frame["text"].map(normalize_text_key)
    frame = frame.assign(_text_key=key)
    frame = frame.drop_duplicates(subset=["id"], keep="first")
    frame = frame.drop_duplicates(subset=["_text_key"], keep="first")
    return frame.drop(columns=["_text_key"]).reset_index(drop=True)


def make_split(
    frame: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    val_fraction: float = VAL_FRACTION,
    test_fraction: float = TEST_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/validation/test, stratified by label."""
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be between 0 and 1")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be less than 1")

    counts = frame["label"].value_counts()
    if len(counts) < 2:
        raise ValueError("At least two categories are needed for a stratified split")
    if counts.min() < 2:
        raise ValueError("Every category needs at least two rows for a stratified split")

    holdout_fraction = val_fraction + test_fraction
    train, holdout = train_test_split(
        frame,
        test_size=holdout_fraction,
        stratify=frame["label"],
        random_state=seed,
    )
    test_share = test_fraction / holdout_fraction
    validation, test = train_test_split(
        holdout,
        test_size=test_share,
        stratify=holdout["label"],
        random_state=seed,
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def _ids(frame: pd.DataFrame) -> set[str]:
    return set(frame["id"].astype(str))


def _text_keys(frame: pd.DataFrame) -> set[str]:
    return set(frame["text"].map(normalize_text_key))


def check_no_leakage(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Raise if the same ID or normalised resume text appears in two splits."""
    splits = {"train": train, "validation": validation, "test": test}
    for (name_a, frame_a), (name_b, frame_b) in combinations(splits.items(), 2):
        shared_ids = _ids(frame_a) & _ids(frame_b)
        shared_texts = _text_keys(frame_a) & _text_keys(frame_b)
        if shared_ids or shared_texts:
            raise ValueError(
                f"Data leakage between {name_a} and {name_b}: "
                f"{len(shared_ids)} shared IDs, {len(shared_texts)} shared texts"
            )


def split_metadata(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    dataset_sha256: str,
    source_csv: str | Path,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Build the JSON record that makes the split reproducible."""
    total = len(frame)
    return {
        "dataset": DATASET_HANDLE,
        "dataset_url": DATASET_URL,
        "dataset_sha256": dataset_sha256,
        "source_csv": Path(source_csv).as_posix(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "fractions": {
            "train": round(len(train) / total, 4),
            "validation": round(len(validation) / total, 4),
            "test": round(len(test) / total, 4),
        },
        "rows": {
            "total": total,
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "labels": sorted(frame["label"].astype(str).unique().tolist()),
        "label_counts": {
            str(label): int(count)
            for label, count in frame["label"].value_counts().sort_index().items()
        },
        "train_ids": train["id"].astype(str).tolist(),
        "validation_ids": validation["id"].astype(str).tolist(),
        "test_ids": test["id"].astype(str).tolist(),
        "leakage_check": "no shared IDs or normalised resume texts",
    }


def save_split(record: dict, path: str | Path = DEFAULT_SPLIT_PATH) -> Path:
    """Write the split record as readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def load_split(path: str | Path = DEFAULT_SPLIT_PATH) -> dict:
    """Read a saved split record."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def splits_from_metadata(
    frame: pd.DataFrame,
    record: dict,
    dataset_sha256: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild train/validation/test from saved IDs and verify the dataset hash."""
    expected_hash = record.get("dataset_sha256")
    if expected_hash is None:
        raise ValueError("Split file has no dataset_sha256; delete it and regenerate the split")
    if dataset_sha256 is not None and expected_hash != dataset_sha256:
        raise ValueError(
            "The saved split belongs to a different dataset version. "
            "Delete the split file and regenerate it."
        )

    indexed = frame.assign(id=frame["id"].astype(str)).set_index("id", drop=False)
    available = set(indexed.index)
    split_frames: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        wanted = [str(value) for value in record.get(f"{name}_ids", [])]
        if not wanted:
            raise ValueError(f"Split file has no {name} IDs")
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"Split file contains duplicate IDs in {name}")
        missing = [value for value in wanted if value not in available]
        if missing:
            raise ValueError(
                f"Split file references {len(missing)} missing IDs in {name}: {missing[:5]}"
            )
        split_frames[name] = indexed.loc[wanted].reset_index(drop=True)

    used_ids = set().union(*(_ids(part) for part in split_frames.values()))
    if used_ids != _ids(frame):
        raise ValueError("Split file and dataset do not contain the same IDs")
    if sum(len(part) for part in split_frames.values()) != len(frame):
        raise ValueError("Split file does not partition the dataset exactly once")

    return split_frames["train"], split_frames["validation"], split_frames["test"]


def write_processed(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Save the three cleaned splits as CSV files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        part[["id", "text", "label"]].to_csv(out_dir / f"{name}.csv", index=False)
    return out_dir


def dataset_summary(
    raw_rows: int,
    frame: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    """Return row counts, category counts and text-length statistics."""
    lengths = frame["text"].str.len()
    word_counts = frame["text"].str.split().str.len()
    return {
        "dataset": DATASET_HANDLE,
        "rows_raw": int(raw_rows),
        "rows_clean": int(len(frame)),
        "rows_removed": int(raw_rows - len(frame)),
        "split_sizes": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
        "label_counts": {
            str(label): int(count)
            for label, count in frame["label"].value_counts().sort_index().items()
        },
        "text_length": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "mean": round(float(lengths.mean()), 1),
            "max": int(lengths.max()),
        },
        "word_count": {
            "min": int(word_counts.min()),
            "median": float(word_counts.median()),
            "mean": round(float(word_counts.mean()), 1),
            "max": int(word_counts.max()),
            "share_over_350_words": round(float((word_counts > 350).mean()), 4),
        },
    }


def write_json(data: dict, path: str | Path) -> Path:
    """Write a dict as readable JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
