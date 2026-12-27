"""Fast unit tests for scripts/eval_end_to_end.py (no torch or model files needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resumind.schema import CandidateResult, CategoryPrediction, ParsedResume, ScreeningResult
from scripts.eval_end_to_end import compute_skill_metrics, evaluate_records, load_manifest


def test_load_manifest_resolves_relative_paths_and_validates(tmp_path):
    manifest = tmp_path / "labels.jsonl"
    cv = tmp_path / "resumes" / "cv1.txt"
    cv.parent.mkdir()
    cv.write_text("Python developer", encoding="utf-8")

    manifest.write_text(
        json.dumps(
            {
                "job_id": "jd1",
                "job_description": "Python job",
                "resume_file": "resumes/cv1.txt",
                "gold_category": "INFORMATION-TECHNOLOGY",
                "gold_fit": "Good Fit",
                "gold_skills": ["python"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_manifest(manifest)
    assert len(records) == 1
    assert records[0]["resume_file"] == cv


def test_load_manifest_rejects_invalid_fit_label(tmp_path):
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "job_id": "jd1",
                "job_description": "Python job",
                "resume_text": "hello",
                "gold_fit": "Perfect Fit",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid gold_fit"):
        load_manifest(manifest)


def test_compute_skill_metrics_micro_scores():
    metrics = compute_skill_metrics(
        [["python", "sql"], ["docker"]],
        [["Python", "flask"], ["docker", "aws"]],
    )
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 2
    assert metrics["false_negatives"] == 1
    assert metrics["micro_precision"] == pytest.approx(0.5)
    assert metrics["micro_recall"] == pytest.approx(2 / 3, abs=1e-4)


def test_evaluate_records_computes_all_sections():
    def fake_screen(jd, resumes, top_k=10):
        candidates = [
            CandidateResult(
                resume_id="cv1",
                rank=1,
                score=0.9,
                fit_label="Good Fit",
                category=CategoryPrediction(label="INFORMATION-TECHNOLOGY", confidence=0.92),
                parsed=ParsedResume(resume_id="cv1", raw_text="Python SQL", skills=["python", "sql"]),
            ),
            CandidateResult(
                resume_id="cv2",
                rank=2,
                score=0.2,
                fit_label="No Fit",
                category=CategoryPrediction(label="SALES", confidence=0.81),
                parsed=ParsedResume(resume_id="cv2", raw_text="CRM sales", skills=["crm"]),
            ),
        ]
        return ScreeningResult(job_description=jd, candidates=candidates, top_k=top_k, is_stub=False)

    records = [
        {
            "job_id": "jd1",
            "job_description": "Python SQL role",
            "resume_id": "cv1",
            "resume_text": "Python SQL",
            "gold_category": "INFORMATION-TECHNOLOGY",
            "gold_fit": "Good Fit",
            "gold_skills": ["python", "sql"],
        },
        {
            "job_id": "jd1",
            "job_description": "Python SQL role",
            "resume_id": "cv2",
            "resume_text": "CRM sales",
            "gold_category": "SALES",
            "gold_fit": "No Fit",
            "gold_skills": ["crm", "excel"],
        },
    ]

    report = evaluate_records(records, screen_fn=fake_screen)

    assert report["resumes_processed"] == 2
    assert report["resumes_per_second"] is not None
    assert report["metrics"]["category"]["accuracy"] == 1.0
    assert report["metrics"]["fit"]["accuracy"] == 1.0
    assert report["metrics"]["skills"]["micro_precision"] == 1.0
    assert "NDCG@5" in report["metrics"]["ranking"]


def test_evaluate_records_matches_cleaned_pasted_text_and_raises_if_missing():
    from resumind.parsing.api import _text_id
    from resumind.parsing.cleaner import clean_text as clean_resume_text

    dirty_text = "  Python\u00a0Developer\r\n  with   SQL  "
    expected_id = _text_id(clean_resume_text(dirty_text))

    def cleaning_screen(jd, resumes, top_k=10):
        return ScreeningResult(
            job_description=jd,
            candidates=[
                CandidateResult(
                    resume_id=expected_id,
                    rank=1,
                    score=0.9,
                    fit_label="Good Fit",
                    category=CategoryPrediction(label="INFORMATION-TECHNOLOGY", confidence=0.9),
                    parsed=ParsedResume(resume_id=expected_id, raw_text=clean_resume_text(dirty_text)),
                )
            ],
            top_k=top_k,
        )

    report = evaluate_records(
        [
            {
                "job_id": "jd1",
                "job_description": "Python SQL role",
                "resume_text": dirty_text,
                "gold_category": "INFORMATION-TECHNOLOGY",
            }
        ],
        screen_fn=cleaning_screen,
    )
    assert report["metrics"]["category"]["accuracy"] == 1.0

    def dropping_screen(jd, resumes, top_k=10):
        return ScreeningResult(job_description=jd, candidates=[], top_k=top_k)

    with pytest.raises(ValueError, match="Missing candidate"):
        evaluate_records(
            [
                {
                    "job_id": "jd1",
                    "job_description": "Python SQL role",
                    "resume_text": dirty_text,
                }
            ],
            screen_fn=dropping_screen,
        )
