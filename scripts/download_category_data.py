"""Download the Kaggle resume category dataset into data/raw/.

Run from the repository root:

    python scripts/download_category_data.py

The dataset is public, so kagglehub can download it without a Kaggle token.
The CSV is copied to ``data/raw/resume-dataset/Resume.csv`` (gitignored), and
a small manifest with its SHA-256 is written next to it.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from resumind.classification.data import (
    DATASET_HANDLE,
    DATASET_URL,
    DEFAULT_RAW_PATH,
    sha256_file,
)

DESTINATION = DEFAULT_RAW_PATH
MANIFEST = DESTINATION.parent / "manifest.json"


def find_resume_csv(root: Path) -> Path:
    """Find the dataset CSV inside the downloaded folder."""
    preferred = sorted(root.rglob("Resume.csv"))
    if preferred:
        return preferred[0]

    candidates = sorted(root.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {root}")
    return candidates[0]


def main() -> None:
    if DESTINATION.exists():
        print(f"Dataset already exists: {DESTINATION}")
        print(f"SHA-256: {sha256_file(DESTINATION)}")
        return

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required to download the dataset. "
            "Run `pip install -r requirements-dev.txt` first."
        ) from exc

    print(f"Downloading {DATASET_HANDLE} ...")
    source_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    source_csv = find_resume_csv(source_dir)

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_csv, DESTINATION)

    rows = len(pd.read_csv(DESTINATION))
    manifest = {
        "dataset": DATASET_HANDLE,
        "dataset_url": DATASET_URL,
        "source_path": str(source_csv),
        "destination": str(DESTINATION),
        "sha256": sha256_file(DESTINATION),
        "size_bytes": DESTINATION.stat().st_size,
        "rows": rows,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Saved: {DESTINATION}")
    print(f"Rows: {rows}")
    print(f"SHA-256: {manifest['sha256']}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
