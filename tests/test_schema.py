"""Tests for the shared data schema (resumind/schema.py)."""

import json

import pytest

from resumind.schema import (
    CandidateResult,
    CategoryPrediction,
    Entity,
    ParsedResume,
    ScreeningResult,
)


def _sample_parsed() -> ParsedResume:
    text = "Jane Doe\njane@mail.com\nPython developer"
    return ParsedResume(
        resume_id="jane",
        raw_text=text,
        name="Jane Doe",
        email="jane@mail.com",
        skills=["python"],
        graduation_years=[2021],
        years_experience=3.0,
        entities=[
            Entity(text="Jane Doe", label="NAME", start=0, end=8, confidence=0.9),
            Entity(text="jane@mail.com", label="EMAIL", start=9, end=22, source="regex"),
        ],
    )


def _sample_result() -> ScreeningResult:
    candidate = CandidateResult(
        resume_id="jane",
        rank=1,
        score=0.8,
        fit_label="Good Fit",
        fit_probabilities={"No Fit": 0.1, "Potential Fit": 0.1, "Good Fit": 0.8},
        component_scores={"semantic": 0.7},
        matched_skills=["python"],
        missing_skills=["sql"],
        category=CategoryPrediction(label="IT", confidence=0.9, probabilities={"IT": 0.9, "HR": 0.1}),
        parsed=_sample_parsed(),
    )
    return ScreeningResult(job_description="Python developer", candidates=[candidate], top_k=5)


# --- Round trips: record -> dict -> record gives back the same record ---------


def test_entity_offsets_match_text():
    parsed = _sample_parsed()
    for ent in parsed.entities:
        assert parsed.raw_text[ent.start : ent.end] == ent.text


def test_parsed_resume_round_trip():
    parsed = _sample_parsed()
    assert ParsedResume.from_dict(parsed.to_dict()) == parsed


def test_screening_result_round_trip():
    result = _sample_result()
    assert ScreeningResult.from_dict(result.to_dict()) == result


def test_to_dict_is_json_serialisable():
    """The dict form must survive JSON (used by the app and saved outputs)."""
    data = _sample_result().to_dict()
    assert json.loads(json.dumps(data)) == data


def test_shortlist_respects_top_k():
    result = _sample_result()
    result.top_k = 0
    assert result.shortlist == []


# --- Validation: bad values are rejected early --------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": "PERSON"},  # not one of our entity labels
        {"source": "guess"},  # unknown source
        {"start": 5, "end": 2},  # end before start
        {"confidence": 1.5},  # outside [0, 1]
    ],
)
def test_entity_rejects_bad_values(kwargs):
    base = {"text": "x", "label": "NAME", "start": 0, "end": 1}
    with pytest.raises(ValueError):
        Entity(**{**base, **kwargs})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fit_label": "Great Fit"},  # not a dataset label
        {"score": -0.1},  # outside [0, 1]
        {"rank": 0},  # ranks start at 1
    ],
)
def test_candidate_rejects_bad_values(kwargs):
    base = {"resume_id": "r", "rank": 1, "score": 0.5, "fit_label": "No Fit"}
    with pytest.raises(ValueError):
        CandidateResult(**{**base, **kwargs})


def test_category_rejects_bad_confidence():
    with pytest.raises(ValueError):
        CategoryPrediction(label="IT", confidence=2.0)
