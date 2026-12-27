"""Public classification interface.

Owner: Abdelrahman.

Agreed contract (see ``docs/INTERFACES.md``):

    classify(text: str) -> CategoryPrediction

The default ``backend="auto"`` selects the strongest available local model
and caches it in memory so repeated calls stay fast:

    1. ``distilbert``  fine-tuned DistilBERT (``models/distilbert_category/``)
    2. ``bigru``       2-layer BiGRU model (``models/bigru_category/``)
    3. ``tfidf``       TF-IDF + LogReg baseline (``artifacts/tfidf_logreg.joblib``)
    4. ``stub``        returns ``"Unknown"`` with confidence 0 (``is_stub=True``)

DistilBERT leads on short CVs (100-250 words: macro-F1 0.760-0.771 vs.
BiGRU 0.694-0.730 on validation), so it is preferred by default; BiGRU
remains stronger on full-length resumes (macro-F1 0.776 vs. 0.738). An
explicit ``backend="rnn"`` is also supported for the plain ``nn.RNN`` model
(``models/rnn_category/``).

Keeping optional ML imports lazy lets CI run the fast test suite without
installing ``torch``, ``transformers``, or ``joblib``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from resumind.schema import CategoryPrediction

#: Label returned when no trained model is available or text is blank.
UNKNOWN_CATEGORY = "Unknown"

#: Preference order used by ``backend="auto"`` (DistilBERT generalizes best to short CVs).
BACKEND_ORDER: tuple[str, ...] = ("distilbert", "bigru", "tfidf")
EXPLICIT_BACKENDS: tuple[str, ...] = ("distilbert", "bigru", "rnn", "tfidf")
VALID_BACKENDS: frozenset[str] = frozenset({"auto", "bigru", "distilbert", "rnn", "tfidf", "stub"})

_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parents[1]

DEFAULT_DISTILBERT_DIR = _REPO_ROOT / "models" / "distilbert_category"
DEFAULT_BIGRU_DIR = _REPO_ROOT / "models" / "bigru_category"
DEFAULT_RNN_DIR = _REPO_ROOT / "models" / "rnn_category"
DEFAULT_TFIDF_PATH = _PACKAGE_DIR / "artifacts" / "tfidf_logreg.joblib"

# Loaded backend artifacts cached by (backend, path_str).
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _default_path(backend: str) -> Path:
    if backend == "distilbert":
        return DEFAULT_DISTILBERT_DIR
    if backend == "bigru":
        return DEFAULT_BIGRU_DIR
    if backend == "rnn":
        return DEFAULT_RNN_DIR
    if backend == "tfidf":
        return DEFAULT_TFIDF_PATH
    raise ValueError(f"No default path for backend {backend!r}")


def _artifact_exists(backend: str, model_path: Path) -> bool:
    if backend == "distilbert":
        return (model_path / "labels.json").exists() and (
            (model_path / "model.safetensors").exists()
            or (model_path / "pytorch_model.bin").exists()
        )
    if backend in ("bigru", "rnn"):
        return (
            (model_path / "config.json").exists()
            and (model_path / "weights.pt").exists()
            and (model_path / "vocab.json").exists()
        )
    if backend == "tfidf":
        return model_path.is_file()
    return False


def _deps_available(backend: str) -> bool:
    if backend == "distilbert":
        return _module_available("torch") and _module_available("transformers")
    if backend in ("bigru", "rnn"):
        return _module_available("torch")
    if backend == "tfidf":
        return _module_available("joblib") and _module_available("sklearn")
    return True


def _backend_ready(backend: str, model_path: Path | None = None) -> bool:
    path = Path(model_path) if model_path is not None else _default_path(backend)
    return _deps_available(backend) and _artifact_exists(backend, path)


def available_backends() -> list[str]:
    """Return the model backends whose libraries and checkpoints are ready locally."""
    return [backend for backend in EXPLICIT_BACKENDS if _backend_ready(backend)]


def active_backend(backend: str = "auto", model_path: str | Path | None = None) -> str:
    """Resolve which backend ``classify`` will use for the given request."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}")
    if backend != "auto":
        return backend
    if model_path is not None:
        raise ValueError("Pass an explicit backend when specifying model_path")
    for candidate in BACKEND_ORDER:
        if _backend_ready(candidate):
            return candidate
    return "stub"


def clear_model_cache() -> None:
    """Drop all cached classifier models from memory."""
    _MODEL_CACHE.clear()


def _normalise_probabilities(probabilities: dict[str, float]) -> dict[str, float]:
    """Clamp negative drift and renormalise probabilities to sum to 1.0."""
    cleaned = {str(label): max(0.0, float(prob)) for label, prob in probabilities.items()}
    total = sum(cleaned.values())
    if total <= 0.0:
        return cleaned
    return {label: prob / total for label, prob in cleaned.items()}


def _build_prediction(probabilities: dict[str, float]) -> CategoryPrediction:
    normalised = _normalise_probabilities(probabilities)
    if not normalised:
        return CategoryPrediction(label=UNKNOWN_CATEGORY, confidence=0.0, is_stub=True)
    label, confidence = max(normalised.items(), key=lambda item: item[1])
    confidence = min(1.0, max(0.0, float(confidence)))
    return CategoryPrediction(
        label=label,
        confidence=confidence,
        probabilities=normalised,
        is_stub=False,
    )


def _load_distilbert(path: Path) -> tuple[Any, Any, list[str], Any]:
    from resumind.classification.distilbert import load_model, resolve_device

    device = resolve_device(None)
    model, tokenizer, labels = load_model(path)
    model.to(device)
    model.eval()
    return model, tokenizer, labels, device


def _load_bigru(path: Path) -> tuple[Any, dict[str, int], list[str], int, Any]:
    import torch

    from resumind.classification.rnn import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, labels, max_tokens = load_model(path, map_location=device)
    model.to(device)
    model.eval()
    return model, vocab, labels, max_tokens, device


def _load_tfidf(path: Path) -> Any:
    from resumind.classification.baseline import load_model

    return load_model(path)


def _get_backend_bundle(backend: str, model_path: Path) -> Any:
    key = (backend, str(model_path.resolve()))
    if key not in _MODEL_CACHE:
        if backend == "distilbert":
            _MODEL_CACHE[key] = _load_distilbert(model_path)
        elif backend in ("bigru", "rnn"):
            _MODEL_CACHE[key] = _load_bigru(model_path)
        elif backend == "tfidf":
            _MODEL_CACHE[key] = _load_tfidf(model_path)
        else:
            raise ValueError(f"Unsupported backend {backend!r}")
    return _MODEL_CACHE[key]


def _predict_with_backend(backend: str, model_path: Path, text: str) -> dict[str, float]:
    bundle = _get_backend_bundle(backend, model_path)
    if backend == "distilbert":
        from resumind.classification.distilbert import predict_probabilities

        model, tokenizer, labels, device = bundle
        return predict_probabilities(model, tokenizer, text, labels, device=device)

    if backend in ("bigru", "rnn"):
        from resumind.classification.rnn import predict_probabilities

        model, vocab, labels, max_tokens, device = bundle
        return predict_probabilities(model, vocab, text, labels, max_tokens=max_tokens, device=device)

    if backend == "tfidf":
        from resumind.classification.baseline import predict_probabilities

        return predict_probabilities(bundle, text)

    raise ValueError(f"Unsupported backend {backend!r}")


def classify(
    text: str,
    *,
    backend: str = "auto",
    model_path: str | Path | None = None,
) -> CategoryPrediction:
    """Predict the job category of a resume from its text.

    Args:
        text: Raw or cleaned resume text.
        backend: ``"auto"`` (default), ``"distilbert"``, ``"bigru"``,
            ``"tfidf"``, or ``"stub"``.
        model_path: Optional override path when ``backend`` is explicit.

    Returns:
        A ``CategoryPrediction`` matching ``docs/INTERFACES.md``. Falls back to
        ``is_stub=True`` when ``backend="auto"`` and no local model is ready.
    """
    chosen = active_backend(backend=backend, model_path=model_path)
    if chosen == "stub":
        return CategoryPrediction(label=UNKNOWN_CATEGORY, confidence=0.0, is_stub=True)

    path = Path(model_path) if model_path is not None else _default_path(chosen)
    if not _artifact_exists(chosen, path):
        raise FileNotFoundError(
            f"Classifier backend {chosen!r} artifact not found at {path}"
        )
    if not _deps_available(chosen):
        raise RuntimeError(
            f"Missing runtime dependencies for classifier backend {chosen!r}. "
            "Install requirements.txt."
        )

    probabilities = _predict_with_backend(chosen, path, text)
    return _build_prediction(probabilities)
