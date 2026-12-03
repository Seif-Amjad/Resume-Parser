"""The single public entry point: ``screen(job_description, resumes)``.

Owner: saif.

Flow for each resume:
    1. parse      -> ParsedResume        (resumind.parsing, Ahmed)
    2. classify   -> CategoryPrediction  (resumind.classification, Abdelrahman)
    3. mask       -> hide personal details before scoring        (resumind.masking)
    4. score      -> how well the masked resume matches the job description
    5. rank       -> sort by score, best first, and keep the top-K shortlist

**The scorer is currently a STUB.** It measures plain word overlap between
the job description and the masked resume (a lexical baseline). Later steps
replace it with Sentence-BERT similarity, the fine-tuned cross-encoder, skill
overlap and experience match. The signature of ``screen`` and the
``ScreeningResult`` it returns will not change, so the demo app can be built
against it now.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import BinaryIO, Union

from resumind.classification.api import classify
from resumind.masking import mask_resume
from resumind.parsing.api import parse, parse_text
from resumind.schema import CandidateResult, ParsedResume, ScreeningResult

#: What ``screen`` accepts for each resume:
#:   - ParsedResume       : used as-is
#:   - str                : the resume's plain text
#:   - os.PathLike        : path to a resume file (use pathlib.Path, not str)
#:   - binary file object : e.g. Streamlit's UploadedFile
ResumeInput = Union[ParsedResume, str, os.PathLike, BinaryIO]

# A few very common English words that carry no meaning for matching.
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or our the to we will with you your".split()
)
# Words: letters/digits plus symbols used in skill names (c++, c#, node.js).
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.]*")

# Stub thresholds that map the overlap score to a fit label.
_POTENTIAL_FIT_THRESHOLD = 0.2
_GOOD_FIT_THRESHOLD = 0.5


def _tokens(text: str) -> set[str]:
    """Lowercase content words of ``text`` (stopwords removed)."""
    words = (w.rstrip(".") for w in _TOKEN_RE.findall(text.lower()))
    return {w for w in words if w and w not in _STOPWORDS}


def _lexical_score(job_description: str, resume_text: str) -> float:
    """STUB scorer: share of job-description words that appear in the resume.

    Returns a value in [0, 1]: 1.0 means every content word of the job
    description also occurs in the resume.
    """
    jd_words = _tokens(job_description)
    if not jd_words:
        return 0.0
    return len(jd_words & _tokens(resume_text)) / len(jd_words)


def _fit_label(score: float) -> str:
    """Map a score in [0, 1] to No / Potential / Good Fit (stub thresholds)."""
    if score >= _GOOD_FIT_THRESHOLD:
        return "Good Fit"
    if score >= _POTENTIAL_FIT_THRESHOLD:
        return "Potential Fit"
    return "No Fit"


def _to_parsed(resume: ResumeInput) -> ParsedResume:
    """Turn any accepted resume input into a ParsedResume."""
    if isinstance(resume, ParsedResume):
        return resume
    if isinstance(resume, str):
        return parse_text(resume)
    return parse(resume)


def screen(
    job_description: str,
    resumes: Iterable[ResumeInput],
    top_k: int = 10,
) -> ScreeningResult:
    """Score and rank resumes against a job description.

    Args:
        job_description: The job description text pasted by the recruiter.
        resumes: Resumes as ParsedResume objects, plain text strings, file
            paths (pathlib.Path) or open binary files.
        top_k: How many candidates the shortlist keeps.

    Returns:
        A ScreeningResult with every candidate sorted best first (rank 1 is
        the best) and ``shortlist`` holding the top ``top_k``.
    """
    if not job_description or not job_description.strip():
        raise ValueError("job_description must not be empty")
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")

    scored: list[tuple[float, ParsedResume]] = []
    for resume in resumes:
        parsed = _to_parsed(resume)
        # Score the masked text, so names, gender, age etc. cannot affect the ranking.
        masked_text = mask_resume(parsed)
        scored.append((_lexical_score(job_description, masked_text), parsed))

    # Best score first; resume_id breaks ties so the order is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1].resume_id))

    candidates = [
        CandidateResult(
            resume_id=parsed.resume_id,
            rank=rank,
            score=score,
            fit_label=_fit_label(score),
            component_scores={"lexical": score},
            category=classify(parsed.raw_text),
            parsed=parsed,
        )
        for rank, (score, parsed) in enumerate(scored, start=1)
    ]
    return ScreeningResult(
        job_description=job_description,
        candidates=candidates,
        top_k=top_k,
        is_stub=True,
    )
