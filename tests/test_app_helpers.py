"""Fast tests for Streamlit demo pure-Python helpers (no streamlit install needed)."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.helpers import (
    SAMPLE_JOB_DESCRIPTION,
    SAMPLE_RESUMES,
    build_export_csv,
    build_export_json,
    build_shortlist_rows,
    fit_badge_color,
    make_text_upload,
    summarize_screening,
    top_category_probabilities,
)
from resumind.schema import CandidateResult, CategoryPrediction, ParsedResume, ScreeningResult


def make_result() -> ScreeningResult:
    candidates = [
        CandidateResult(
            resume_id="sara",
            rank=1,
            score=0.88,
            fit_label="Good Fit",
            component_scores={"semantic": 0.9, "fit": 0.85, "skills": 0.8, "experience": 1.0},
            matched_skills=["python", "sql"],
            missing_skills=["kubernetes"],
            category=CategoryPrediction(
                label="INFORMATION-TECHNOLOGY",
                confidence=0.91,
                probabilities={"INFORMATION-TECHNOLOGY": 0.91, "ENGINEERING": 0.06, "CONSULTANT": 0.03},
            ),
            parsed=ParsedResume(
                resume_id="sara",
                raw_text="Python SQL",
                name="Sara Ahmed",
                email="sara@example.com",
                skills=["python", "sql"],
                years_experience=4.0,
            ),
        ),
        CandidateResult(
            resume_id="laila",
            rank=2,
            score=0.14,
            fit_label="No Fit",
            component_scores={"semantic": 0.1, "fit": 0.15, "skills": 0.0},
            matched_skills=[],
            missing_skills=["python", "sql"],
            category=CategoryPrediction(label="CHEF", confidence=0.95, probabilities={"CHEF": 0.95}),
            parsed=ParsedResume(resume_id="laila", raw_text="Pastry chef", years_experience=7.0),
        ),
    ]
    return ScreeningResult(job_description=SAMPLE_JOB_DESCRIPTION, candidates=candidates, top_k=1, is_stub=False)


def test_build_shortlist_rows_respects_top_k():
    result = make_result()
    assert len(build_shortlist_rows(result, shortlist_only=True)) == 1
    assert len(build_shortlist_rows(result, shortlist_only=False)) == 2


def test_build_export_csv_and_json_round_trip():
    result = make_result()
    csv_text = build_export_csv(result.candidates)
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    assert len(rows) == 2
    assert rows[0]["resume_id"] == "sara"
    assert rows[0]["category"] == "INFORMATION-TECHNOLOGY"
    assert rows[0]["matched_skills"] == "python, sql"
    assert rows[0]["missing_skills"] == "kubernetes"

    parsed_json = json.loads(build_export_json(result))
    assert parsed_json["candidates"][0]["resume_id"] == "sara"


def test_summarize_screening_and_helpers():
    result = make_result()
    summary = summarize_screening(result, elapsed_seconds=0.5)

    assert summary["total_candidates"] == 2
    assert summary["shortlist_size"] == 1
    assert summary["good_fit"] == 1
    assert summary["no_fit"] == 1
    assert summary["resumes_per_second"] == 4.0

    top = top_category_probabilities(result.candidates[0].category, limit=2)
    assert top == [("INFORMATION-TECHNOLOGY", 0.91), ("ENGINEERING", 0.06)]
    assert fit_badge_color("Good Fit") != fit_badge_color("No Fit")


def test_sample_resumes_wrap_as_named_bytes_io():
    assert len(SAMPLE_RESUMES) == 3
    for name, text in SAMPLE_RESUMES.items():
        stream = make_text_upload(name, text)
        assert stream.name == name
        assert len(stream.read()) > 50
