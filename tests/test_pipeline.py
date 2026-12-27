"""Tests for parsing, the classification stub and the screen() entry point.

The fast screen() tests use the stand-in models from conftest.py; the slow one
uses the real models.
"""

import io

import pytest

import resumind
from resumind import model_loading, pipeline
from resumind.classification import classify
from resumind.parsing import parse, parse_text
from resumind.schema import CategoryPrediction, Entity, ParsedResume, ScreeningResult

JOB = "Looking for a Python developer with machine learning and SQL experience."
MATCHING = "Python developer. Built machine learning models and wrote SQL queries. contact: ali@mail.com"
UNRELATED = "Pastry chef with ten years of baking and cake decorating experience."


# --- Parsing stub --------------------------------------------------------------


def test_parse_text_returns_parsed_resume_with_email():
    parsed = parse_text(MATCHING)
    assert isinstance(parsed, ParsedResume)
    assert parsed.raw_text == MATCHING
    assert parsed.email == "ali@mail.com"
    email = next(e for e in parsed.entities if e.label == "EMAIL")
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


def test_parse_rejects_corrupt_pdf(tmp_path):
    path = tmp_path / "cv.pdf"
    path.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError):
        parse(path)


# --- Classification contract ---------------------------------------------------


def test_classify_returns_category_prediction():
    prediction = classify(MATCHING)
    assert isinstance(prediction, CategoryPrediction)
    assert 0.0 <= prediction.confidence <= 1.0
    if prediction.is_stub:
        assert prediction.label == "Unknown"
    else:
        assert prediction.label in prediction.probabilities
        assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-4)


# --- screen() ------------------------------------------------------------------


def test_screen_ranks_matching_resume_first(fake_models):
    result = resumind.screen(JOB, [UNRELATED, MATCHING])
    assert isinstance(result, ScreeningResult)
    assert not result.is_stub
    assert result.candidates[0].parsed.raw_text == MATCHING
    assert result.candidates[0].score > result.candidates[1].score


def test_screen_explains_each_candidate(fake_models):
    best = resumind.screen(JOB, [UNRELATED, MATCHING]).candidates[0]
    assert best.fit_label == "Good Fit"
    assert best.fit_probabilities["Good Fit"] == 0.7
    assert best.matched_skills == ["machine learning", "python", "sql"]
    assert best.missing_skills == []
    # The job asks for no years, so experience is unknown and left out.
    assert set(best.component_scores) == {"semantic", "fit", "skills"}


def test_screen_scorer_changes_what_is_ranked_by(fake_models):
    semantic = resumind.screen(JOB, [MATCHING]).candidates[0]
    hand = resumind.screen(JOB, [MATCHING], scorer="hand").candidates[0]
    parts = hand.component_scores
    assert semantic.score == semantic.component_scores["semantic"]
    expected = 0.3 * parts["semantic"] + 0.5 * parts["fit"] + 0.2 * parts["skills"]
    assert hand.score == pytest.approx(expected)


def test_screen_ranks_are_consecutive_and_scores_sorted(fake_models):
    result = resumind.screen(JOB, [UNRELATED, MATCHING, "SQL analyst"])
    assert [c.rank for c in result.candidates] == [1, 2, 3]
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_screen_shortlist_respects_top_k(fake_models):
    result = resumind.screen(JOB, [UNRELATED, MATCHING, "SQL analyst"], top_k=2)
    assert len(result.candidates) == 3
    assert len(result.shortlist) == 2


def test_screen_accepts_mixed_inputs(fake_models, tmp_path):
    path = tmp_path / "file_cv.txt"
    path.write_text(UNRELATED, encoding="utf-8")
    result = resumind.screen(JOB, [parse_text(MATCHING), path, "Python"])
    assert {c.resume_id for c in result.candidates} >= {"file_cv"}
    assert len(result.candidates) == 3


def test_screen_keeps_two_files_with_the_same_name(fake_models):
    resumes = [parse_text(MATCHING, resume_id="cv"), parse_text(UNRELATED, resume_id="cv")]
    result = resumind.screen(JOB, resumes)
    assert [c.parsed.raw_text for c in result.candidates] == [MATCHING, UNRELATED]


def test_screen_is_deterministic(fake_models):
    inputs = [UNRELATED, MATCHING, "SQL analyst"]
    first = resumind.screen(JOB, inputs)
    second = resumind.screen(JOB, list(reversed(inputs)))
    assert [c.resume_id for c in first.candidates] == [c.resume_id for c in second.candidates]


def test_screen_with_no_resumes_returns_empty():
    assert resumind.screen(JOB, []).candidates == []


def test_screen_warns_when_the_ner_model_is_missing(fake_models):
    with pytest.warns(UserWarning, match="NER model not found"):
        resumind.screen(JOB, [MATCHING])


def no_models(name, loader):
    return None


def test_screen_says_if_ner_was_used(fake_models):
    with_ner = parse_text(MATCHING)
    with_ner.is_stub = False  # what parse_text sets once NER has run
    assert resumind.screen(JOB, [with_ner]).ner_used
    assert not resumind.screen(JOB, [with_ner, UNRELATED]).ner_used


def find_sara(text):
    """Stand-in for the LSTM: marks the name on the first line."""
    return [Entity(text="Sara Ali", label="NAME", start=0, end=8, source="ner")]


def load_find_sara():
    return find_sara


def test_screen_hides_names_found_by_ner(fake_models, monkeypatch):
    scored_texts = []

    def save_texts(job_description, resume_texts):
        scored_texts.extend(resume_texts)
        return [0.5] * len(resume_texts)

    monkeypatch.setattr(pipeline, "load_ner_predictor", load_find_sara)
    monkeypatch.setattr(pipeline, "semantic_scores", save_texts)
    result = resumind.screen(JOB, ["Sara Ali\nPython developer. Sara wrote SQL."])

    assert result.ner_used
    assert scored_texts == ["[NAME]\nPython developer. [NAME] wrote SQL."]


def test_screen_needs_the_cross_encoder(fake_models, monkeypatch):
    monkeypatch.setattr(pipeline, "load_trained_model", no_models)
    with pytest.raises(FileNotFoundError, match="train_cross_encoder.py"):
        resumind.screen(JOB, [MATCHING])


@pytest.mark.parametrize("bad_args", [("", ["x"]), ("   ", ["x"])])
def test_screen_rejects_empty_job_description(bad_args):
    with pytest.raises(ValueError):
        resumind.screen(*bad_args)


def test_screen_rejects_bad_top_k():
    with pytest.raises(ValueError):
        resumind.screen(JOB, [MATCHING], top_k=0)


def test_screen_rejects_unknown_scorer():
    with pytest.raises(ValueError):
        resumind.screen(JOB, [MATCHING], scorer="magic")


# --- Finding the trained models --------------------------------------------------


def test_find_model_prefers_the_local_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(model_loading, "LOCAL_FOLDER", tmp_path)
    monkeypatch.setattr(model_loading, "HUB_NAMES", {"bilstm_crf": "team/lstm"})
    assert model_loading.find_model("bilstm_crf") == "team/lstm"

    (tmp_path / "bilstm_crf").mkdir()
    (tmp_path / "bilstm_crf" / "model.pt").write_bytes(b"")
    assert model_loading.find_model("bilstm_crf") == str(tmp_path / "bilstm_crf")


@pytest.mark.slow
def test_screen_with_the_real_models():
    if model_loading.find_model("cross_encoder") is None:
        pytest.skip("models/cross_encoder is not trained (run scripts/train_cross_encoder.py)")

    result = resumind.screen(JOB, [UNRELATED, MATCHING])

    assert result.candidates[0].parsed.raw_text == MATCHING
    for candidate in result.candidates:
        assert sum(candidate.fit_probabilities.values()) == pytest.approx(1.0, abs=1e-4)
