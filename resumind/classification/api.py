"""Public classification interface.

Owner: Abdelrahman. **This file is currently a STUB written by saif** so the
pipeline can run before the real classifier exists. Abdelrahman replaces the
body of ``classify``; its name, argument and return type must stay the same.
"""

from __future__ import annotations

from resumind.schema import CategoryPrediction

#: Label the stub returns, so nobody mistakes it for a real prediction.
UNKNOWN_CATEGORY = "Unknown"


def classify(text: str) -> CategoryPrediction:
    """Predict the job category of a resume from its text.

    STUB: always returns "Unknown" with confidence 0.
    """
    return CategoryPrediction(label=UNKNOWN_CATEGORY, confidence=0.0, is_stub=True)
