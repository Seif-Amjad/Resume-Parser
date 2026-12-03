"""Resume job-category classification.

Owner: Abdelrahman

Will contain: the TF-IDF + Logistic Regression / SVM baseline, the
BiLSTM/GRU model, and the fine-tuned DistilBERT classifier (long resumes
chunked into 512-token windows and averaged).

Public entry point (agreed interface, see docs/INTERFACES.md):
``classify(text) -> CategoryPrediction``.
"""

from resumind.classification.api import classify

__all__ = ["classify"]
