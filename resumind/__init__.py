"""ResuMind: an ATS-style resume screening system (NLP course project #24).

Pipeline (see README.md):
    resume file -> text extraction -> NER + rules      (resumind.parsing,        Ahmed)
                -> job category classifier           (resumind.classification, Abdelrahman)
                -> bias masking -> scoring + ranking (resumind.ranking,        saif)
"""

__version__ = "0.1.0"

from resumind.pipeline import screen  # noqa: E402  (after __version__ on purpose)

__all__ = ["__version__", "screen"]
