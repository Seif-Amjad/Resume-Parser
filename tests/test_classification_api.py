"""Fast tests for the classification public API (no torch or model files needed)."""

from __future__ import annotations

import pytest

import resumind.classification.api as cls_api
from resumind.schema import CategoryPrediction


@pytest.fixture(autouse=True)
def reset_cache():
    cls_api.clear_model_cache()
    yield
    cls_api.clear_model_cache()


def test_classify_stub_backend_returns_unknown_stub():
    prediction = cls_api.classify("Python developer with SQL", backend="stub")
    assert isinstance(prediction, CategoryPrediction)
    assert prediction.label == cls_api.UNKNOWN_CATEGORY
    assert prediction.confidence == 0.0
    assert prediction.is_stub is True


def test_active_backend_falls_back_to_stub_when_nothing_available(monkeypatch):
    monkeypatch.setattr(cls_api, "_backend_ready", lambda backend, model_path=None: False)

    assert cls_api.available_backends() == []
    assert cls_api.active_backend() == "stub"
    prediction = cls_api.classify("Python developer")
    assert prediction.is_stub is True


def test_active_backend_prefers_distilbert_then_bigru_then_tfidf(monkeypatch):
    ready = {"tfidf"}
    monkeypatch.setattr(cls_api, "_backend_ready", lambda backend, model_path=None: backend in ready)
    assert cls_api.active_backend() == "tfidf"

    ready.add("bigru")
    assert cls_api.active_backend() == "bigru"

    ready.add("distilbert")
    assert cls_api.active_backend() == "distilbert"


def test_classify_caches_loaded_model_and_normalises_probabilities(monkeypatch, tmp_path):
    model_file = tmp_path / "tfidf.joblib"
    model_file.write_bytes(b"fake")
    loads = []

    def fake_load(path):
        loads.append(path)
        return object()

    def fake_predict(backend, model_path, text):
        bundle = cls_api._get_backend_bundle(backend, model_path)
        assert bundle is not None
        # Slight rounding overshoot should be renormalised cleanly.
        return {"INFORMATION-TECHNOLOGY": 0.800001, "HR": 0.200001, "SALES": 0.0}

    monkeypatch.setattr(cls_api, "_deps_available", lambda backend: True)
    monkeypatch.setattr(cls_api, "_load_tfidf", fake_load)
    monkeypatch.setattr(cls_api, "_predict_with_backend", fake_predict)

    first = cls_api.classify("Python SQL", backend="tfidf", model_path=model_file)
    second = cls_api.classify("Docker AWS", backend="tfidf", model_path=model_file)

    assert first.is_stub is False
    assert first.label == "INFORMATION-TECHNOLOGY"
    assert sum(first.probabilities.values()) == pytest.approx(1.0)
    assert 0.0 <= first.confidence <= 1.0
    assert second.label == "INFORMATION-TECHNOLOGY"
    assert len(loads) == 1


def test_classify_rejects_unknown_backend_and_missing_artifact(tmp_path):
    with pytest.raises(ValueError, match="Unknown backend"):
        cls_api.classify("text", backend="xgboost")

    with pytest.raises(ValueError, match="explicit backend"):
        cls_api.active_backend(backend="auto", model_path=tmp_path)

    with pytest.raises(FileNotFoundError, match="artifact not found"):
        cls_api.classify("text", backend="tfidf", model_path=tmp_path / "missing.joblib")
