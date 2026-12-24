"""Shared fixtures."""

import pytest

from resumind import pipeline


def fake_load_trained_model(name, loader):
    """A cross-encoder that is never really used."""
    return "tokenizer", "model"


def no_ner_predictor():
    return None


def fake_semantic_scores(job_description, resume_texts):
    """Share of the job's words that are in each resume."""
    job_words = set(job_description.lower().split())
    scores = []
    for text in resume_texts:
        shared = job_words & set(text.lower().split())
        scores.append(len(shared) / len(job_words))
    return scores


def fake_fit_probabilities(job_description, resume_texts, model, tokenizer, chunked=False):
    """Good Fit for resumes that mention Python, No Fit for the rest."""
    results = []
    for text in resume_texts:
        if "Python" in text:
            results.append({"No Fit": 0.1, "Potential Fit": 0.2, "Good Fit": 0.7})
        else:
            results.append({"No Fit": 0.8, "Potential Fit": 0.1, "Good Fit": 0.1})
    return results


@pytest.fixture
def fake_models(monkeypatch):
    """screen() with simple stand-ins, so fast tests need no torch and no model files."""
    monkeypatch.setattr(pipeline, "load_trained_model", fake_load_trained_model)
    monkeypatch.setattr(pipeline, "load_ner_predictor", no_ner_predictor)
    monkeypatch.setattr(pipeline, "semantic_scores", fake_semantic_scores)
    monkeypatch.setattr(pipeline, "fit_probabilities", fake_fit_probabilities)
