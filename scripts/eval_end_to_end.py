"""End-to-end evaluation script for the ResuMind screening pipeline.

Supports two modes:

1. **Hand-labelled real-world test set** (the team's 30-50 annotated resumes):

       python scripts/eval_end_to_end.py --manifest data/real_world/labels.jsonl

   Each JSONL line describes one (job_description, resume) evaluation item:
       {
         "job_id": "jd-python-01",
         "job_description": "Looking for a Python backend engineer...",
         "resume_file": "resumes/cv_01.pdf",   // or "resume_text": "..."
         "resume_id": "cv_01",                  // optional
         "gold_category": "INFORMATION-TECHNOLOGY", // optional
         "gold_fit": "Good Fit",                // optional: No Fit / Potential Fit / Good Fit
         "gold_skills": ["python", "sql"]       // optional
       }

2. **Pipeline smoke / throughput benchmark** (works immediately without the
   hand-labelled set by sampling clean resumes from the category test split):

       python scripts/eval_end_to_end.py --benchmark-category-sample 20

Reports end-to-end runtime, throughput (resumes/sec), and whichever gold
metrics are available: category accuracy & macro-F1, fit accuracy & macro-F1,
skill micro-F1, and ranking metrics (P@K, NDCG@K, MRR).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import resumind
from resumind.classification.api import active_backend
from resumind.classification.metrics import classification_metrics
from resumind.parsing.api import _text_id
from resumind.parsing.cleaner import clean_text as clean_resume_text
from resumind.ranking.metrics import ranking_metrics
from resumind.schema import FIT_LABELS

DEFAULT_OUTPUT_PATH = Path("reports/evaluation/end_to_end.json")
DEFAULT_SAMPLE_JOB = (
    "We are hiring a Software Engineer with strong Python, SQL, machine learning, "
    "REST API, Docker, and cloud deployment experience. 3+ years of experience preferred."
)


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate a JSONL manifest of hand-labelled real-world examples."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records: list[dict[str, Any]] = []
    base_dir = manifest_path.parent
    for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not item.get("job_id") or not item.get("job_description"):
            raise ValueError(f"Line {line_no}: missing 'job_id' or 'job_description'")
        if "resume_file" not in item and "resume_text" not in item:
            raise ValueError(f"Line {line_no}: must provide 'resume_file' or 'resume_text'")
        if "gold_fit" in item and item["gold_fit"] is not None and item["gold_fit"] not in FIT_LABELS:
            raise ValueError(f"Line {line_no}: invalid gold_fit {item['gold_fit']!r}")

        resolved = dict(item)
        if resolved.get("resume_file"):
            file_path = Path(resolved["resume_file"])
            if not file_path.is_absolute():
                file_path = base_dir / file_path
            resolved["resume_file"] = file_path
        records.append(resolved)

    if not records:
        raise ValueError(f"Manifest {manifest_path} contains no records")
    return records


def compute_skill_metrics(
    gold_lists: list[list[str]],
    predicted_lists: list[list[str]],
) -> dict[str, float | int]:
    """Compute micro-averaged precision, recall, and F1 over normalised skill sets."""
    tp = fp = fn = 0
    for gold, pred in zip(gold_lists, predicted_lists, strict=True):
        gold_set = {skill.strip().lower() for skill in gold if skill.strip()}
        pred_set = {skill.strip().lower() for skill in pred if skill.strip()}
        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "examples": len(gold_lists),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "micro_precision": round(precision, 4),
        "micro_recall": round(recall, 4),
        "micro_f1": round(f1, 4),
    }


def evaluate_records(
    records: list[dict[str, Any]],
    *,
    top_k: int = 10,
    screen_fn=resumind.screen,
) -> dict[str, Any]:
    """Run ``screen_fn`` grouped by ``job_id`` and compute all available metrics."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["job_id"])].append(record)

    cat_true: list[str] = []
    cat_pred: list[str] = []
    fit_true: list[str] = []
    fit_pred: list[str] = []
    skill_gold: list[list[str]] = []
    skill_pred: list[list[str]] = []
    rank_job_ids: list[str] = []
    rank_labels: list[str] = []
    rank_scores: list[float] = []

    is_screen_stub = False
    is_category_stub = False
    is_parser_stub = False
    total_resumes = 0

    start_time = time.perf_counter()
    for job_id, items in grouped.items():
        job_description = str(items[0]["job_description"])
        inputs = []
        id_order = []
        for idx, item in enumerate(items):
            if item.get("resume_file"):
                file_path = Path(item["resume_file"])
                inputs.append(file_path)
                id_order.append(file_path.stem)
            else:
                text = str(item["resume_text"])
                inputs.append(text)
                id_order.append(str(item.get("resume_id") or f"{job_id}-{idx}"))

        result = screen_fn(job_description, inputs, top_k=top_k)
        is_screen_stub = is_screen_stub or bool(result.is_stub)
        total_resumes += len(items)

        by_id: dict[str, deque] = defaultdict(deque)
        for candidate in result.candidates:
            by_id[candidate.resume_id].append(candidate)

        for idx, (item, fallback_id) in enumerate(zip(items, id_order, strict=True)):
            candidate = None
            candidate_keys = [fallback_id]
            if not item.get("resume_file"):
                # parse_text() hashes clean_resume_text(raw_text), so match that exact ID.
                candidate_keys.append(_text_id(clean_resume_text(str(item["resume_text"]))))

            for key in candidate_keys:
                if by_id[key]:
                    candidate = by_id[key].popleft()
                    break

            if candidate is None:
                raise ValueError(
                    f"Missing candidate in screen() output for job {job_id!r}, "
                    f"item {idx} (tried IDs {candidate_keys})"
                )

            if candidate.category is not None:
                is_category_stub = is_category_stub or bool(candidate.category.is_stub)
            if candidate.parsed is not None:
                is_parser_stub = is_parser_stub or bool(candidate.parsed.is_stub)

            if item.get("gold_category") and candidate.category is not None:
                cat_true.append(str(item["gold_category"]))
                cat_pred.append(str(candidate.category.label))

            if item.get("gold_fit"):
                fit_true.append(str(item["gold_fit"]))
                fit_pred.append(str(candidate.fit_label))
                rank_job_ids.append(job_id)
                rank_labels.append(str(item["gold_fit"]))
                rank_scores.append(float(candidate.score))

            if item.get("gold_skills") is not None and candidate.parsed is not None:
                skill_gold.append(list(item["gold_skills"]))
                skill_pred.append(list(candidate.parsed.skills))

    elapsed = time.perf_counter() - start_time
    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "jobs": len(grouped),
        "resumes_processed": total_resumes,
        "elapsed_seconds": round(elapsed, 4),
        "resumes_per_second": round(total_resumes / elapsed, 2) if elapsed > 0 else None,
        "component_status": {
            "category_backend": active_backend(),
            "screen_is_stub": is_screen_stub,
            "category_is_stub": is_category_stub,
            "parser_is_stub": is_parser_stub,
        },
        "metrics": {},
    }

    if cat_true:
        labels = sorted(set(cat_true) | set(cat_pred))
        report["metrics"]["category"] = classification_metrics(cat_true, cat_pred, labels)
    if fit_true:
        report["metrics"]["fit"] = classification_metrics(fit_true, fit_pred, list(FIT_LABELS))
        report["metrics"]["ranking"] = ranking_metrics(
            rank_job_ids, rank_labels, rank_scores, ks=(5, 10)
        )["metrics"]
    if skill_gold:
        report["metrics"]["skills"] = compute_skill_metrics(skill_gold, skill_pred)
    return report


def build_category_benchmark_records(sample_size: int) -> list[dict[str, Any]]:
    """Build evaluation records from the cleaned category test split for throughput testing."""
    import pandas as pd

    test_csv = Path("data/processed/category/test.csv")
    if not test_csv.exists():
        raise FileNotFoundError(
            f"{test_csv} not found. Run `python scripts/prepare_category_data.py` first."
        )
    frame = pd.read_csv(test_csv).head(sample_size)
    return [
        {
            "job_id": "benchmark-se-01",
            "job_description": DEFAULT_SAMPLE_JOB,
            "resume_id": str(row["id"]),
            "resume_text": str(row["text"]),
            "gold_category": str(row["label"]),
        }
        for _, row in frame.iterrows()
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="Path to hand-labelled JSONL manifest.")
    group.add_argument(
        "--benchmark-category-sample",
        type=int,
        help="Run end-to-end throughput & category check on N rows from category test.csv.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.manifest is not None:
        records = load_manifest(args.manifest)
        mode = "hand_labelled_manifest"
    else:
        records = build_category_benchmark_records(args.benchmark_category_sample)
        mode = "category_test_benchmark"

    report = evaluate_records(records, top_k=args.top_k)
    report["mode"] = mode

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    compact = {
        "mode": mode,
        "resumes_processed": report["resumes_processed"],
        "elapsed_seconds": report["elapsed_seconds"],
        "resumes_per_second": report["resumes_per_second"],
        "component_status": report["component_status"],
        "output": args.output.as_posix(),
    }
    if "category" in report["metrics"]:
        cat = report["metrics"]["category"]
        compact["category_accuracy"] = round(cat["accuracy"], 4)
        compact["category_macro_f1"] = round(cat["macro_f1"], 4)
    if "fit" in report["metrics"]:
        fit = report["metrics"]["fit"]
        compact["fit_accuracy"] = round(fit["accuracy"], 4)
        compact["fit_macro_f1"] = round(fit["macro_f1"], 4)
    if "skills" in report["metrics"]:
        compact["skills_micro_f1"] = report["metrics"]["skills"]["micro_f1"]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
