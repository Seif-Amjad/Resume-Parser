"""Read and write the category label names used by the classifier.

The label file is committed so the API, tests and app always agree on the
same order and spelling. The names come from the Kaggle dataset's ``Category``
column (for example ``INFORMATION-TECHNOLOGY``).
"""

from __future__ import annotations

import json
from pathlib import Path

from resumind.classification.data import DATASET_HANDLE

DEFAULT_LABELS_PATH = Path(__file__).resolve().parent / "artifacts" / "label_names.json"


def save_labels(
    labels: list[str] | tuple[str, ...],
    path: str | Path = DEFAULT_LABELS_PATH,
    dataset_sha256: str | None = None,
) -> Path:
    """Save sorted, non-empty label names with the dataset hash."""
    cleaned = sorted({str(label).strip() for label in labels if str(label).strip()})
    if not cleaned:
        raise ValueError("Cannot save an empty label list")

    payload = {
        "dataset": DATASET_HANDLE,
        "dataset_sha256": dataset_sha256,
        "labels": cleaned,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_labels(path: str | Path = DEFAULT_LABELS_PATH) -> list[str]:
    """Load the committed label names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Label file not found: {path}. Run `python scripts/prepare_category_data.py` first."
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = payload.get("labels") if isinstance(payload, dict) else payload
    if not labels:
        raise ValueError(f"No labels found in {path}")
    return [str(label) for label in labels]
