"""Tests for the stubs and the screen() entry point.

These check the *interfaces* (types, ordering, shortlist size), which stay
the same when the stubs are replaced by the real models.
"""

import io

import pytest

import resumind
from resumind.classification import classify
from resumind.parsing import parse, parse_text
from resumind.schema import CategoryPrediction, ParsedResume, ScreeningResult

JOB = "Looking for a Python developer with machine learning and SQL experience."
MATCHING = "Python developer. Built machine learning models and wrote SQL queries. contact: ali@mail.com"
UNRELATED = "Pastry chef with ten years of baking and cake decorating experience."


# --- Parsing stub --------------------------------------------------------------


def test_parse_text_returns_parsed_resume_with_email():
    parsed = parse_text(MATCHING)
    assert isinstance(parsed, ParsedResume)
    assert parsed.raw_text == MATCHING
    assert parsed.email == "ali@mail.com"
    email = parsed.entities[0]
    assert MATCHING[email.start : email.end] == "ali@mail.com"


def test_parse_text_id_is_stable():
    assert parse_text(MATCHING).resume_id == parse_text(MATCHING).resume_id
    assert parse_text(MATCHING).resume_id != parse_text(UNRELATED).resume_id


def test_parse_reads_txt_path(tmp_path):
    path = tmp_path / "ali_cv.txt"
    path.write_text(MATCHING, encoding="utf-8")
    parsed = parse(path)
    assert parsed.resume_id == "ali_cv"
    assert parsed.source_file == "ali_cv.txt"
    assert parsed.raw_text == MATCHING


def test_parse_reads_uploaded_file_object():
    upload = io.BytesIO(MATCHING.encode("utf-8"))
    upload.name = "upload.txt"  # Streamlit's UploadedFile also has .name
    assert parse(upload).resume_id == "upload"


def test_parse_stub_rejects_pdf(tmp_path):
    path = tmp_path / "cv.pdf"
    path.write_bytes(b"%PDF-1.4")
    # With pdfplumber installed the corrupt file is rejected by the PDF
    # reader; in the minimal CI environment the lazy import fails instead.
    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        expected_error = ImportError
    else:
        expected_error = ValueError
    with pytest.raises(expected_error):
        parse(path)


# --- Classification stub -------------------------------------------------------


def test_classify_stub_returns_category_prediction():
    prediction = classify(MATCHING)
    assert isinstance(prediction, CategoryPrediction)
    assert prediction.is_stub


# --- screen() ------------------------------------------------------------------


def test_screen_ranks_matching_resume_first():
    result = resumind.screen(JOB, [UNRELATED, MATCHING])
    assert isinstance(result, ScreeningResult)
    assert result.candidates[0].parsed.raw_text == MATCHING
    assert result.candidates[0].score > result.candidates[1].score


def test_screen_ranks_are_consecutive_and_scores_sorted():
    result = resumind.screen(JOB, [UNRELATED, MATCHING, "SQL analyst"])
    assert [c.rank for c in result.candidates] == [1, 2, 3]
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_screen_shortlist_respects_top_k():
    result = resumind.screen(JOB, [UNRELATED, MATCHING, "SQL analyst"], top_k=2)
    assert len(result.candidates) == 3
    assert len(result.shortlist) == 2


def test_screen_accepts_mixed_inputs(tmp_path):
    path = tmp_path / "file_cv.txt"
    path.write_text(UNRELATED, encoding="utf-8")
    result = resumind.screen(JOB, [parse_text(MATCHING), path, "Python"])
    assert {c.resume_id for c in result.candidates} >= {"file_cv"}
    assert len(result.candidates) == 3


def test_screen_is_deterministic():
    inputs = [UNRELATED, MATCHING, "SQL analyst"]
    first = resumind.screen(JOB, inputs)
    second = resumind.screen(JOB, list(reversed(inputs)))
    assert [c.resume_id for c in first.candidates] == [c.resume_id for c in second.candidates]


def test_screen_with_no_resumes_returns_empty():
    assert resumind.screen(JOB, []).candidates == []


@pytest.mark.parametrize("bad_args", [("", ["x"]), ("   ", ["x"])])
def test_screen_rejects_empty_job_description(bad_args):
    with pytest.raises(ValueError):
        resumind.screen(*bad_args)


def test_screen_rejects_bad_top_k():
    with pytest.raises(ValueError):
        resumind.screen(JOB, [MATCHING], top_k=0)
