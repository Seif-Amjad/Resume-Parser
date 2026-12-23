"""The single public entry point: ``screen(job_description, resumes)``.

Owner: saif.

Flow for each resume:
    1. parse      -> ParsedResume        (resumind.parsing, Ahmed)
    2. classify   -> CategoryPrediction  (resumind.classification, Abdelrahman)
    3. mask       -> hide personal details before scoring        (resumind.masking)
    4. score      -> semantic, fit, skills and experience        (resumind.ranking)
    5. rank       -> sort by the final score, best first, and keep the top-K shortlist

The final score is the Sentence-BERT similarity by default, because it
ranked best on validation. The fit label comes from the cross-encoder, which
judges each pair on its own, so it can disagree with the rank.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable
from typing import BinaryIO, Union

from resumind.classification.api import classify
from resumind.masking import mask_resume
from resumind.model_loading import load_trained_model
from resumind.parsing.api import parse, parse_text
from resumind.parsing.ner import load_ner_model
from resumind.ranking.cross_encoder import fit_probabilities
from resumind.ranking.cross_encoder import load_model as load_cross_encoder
from resumind.ranking.matching import experience_match, job_skills, required_years, skill_match
from resumind.ranking.scoring import DEFAULT_SCORER, SCORERS, combine, fit_score, rank
from resumind.ranking.semantic import semantic_scores
from resumind.schema import CandidateResult, ParsedResume, ScreeningResult

#: What ``screen`` accepts for each resume:
#:   - ParsedResume       : used as-is
#:   - str                : the resume's plain text
#:   - os.PathLike        : path to a resume file (use pathlib.Path, not str)
#:   - binary file object : e.g. Streamlit's UploadedFile
ResumeInput = Union[ParsedResume, str, os.PathLike, BinaryIO]


def _parse_resumes(resumes) -> list[ParsedResume]:
    """Turn every accepted resume input into a ParsedResume, with NER if we have the model."""
    ner_model = load_trained_model("ner", load_ner_model)
    if ner_model is None:
        warnings.warn("NER model not found: names and locations are not masked. See docs/INTERFACES.md.")
    use_ner = ner_model is not None

    parsed = []
    for resume in resumes:
        if isinstance(resume, ParsedResume):
            parsed.append(resume)
        elif isinstance(resume, str):
            parsed.append(parse_text(resume, use_ner=use_ner, ner_predictor=ner_model))
        else:
            parsed.append(parse(resume, use_ner=use_ner, ner_predictor=ner_model))
    return parsed


def _fit_probabilities(job_description: str, masked_texts: list[str]) -> list[dict[str, float]]:
    """Cross-encoder probabilities for each resume, reading the whole resume in pieces."""
    cross_encoder = load_trained_model("cross_encoder", load_cross_encoder)
    if cross_encoder is None:
        raise FileNotFoundError(
            "Cross-encoder not found in models/cross_encoder. Train it with "
            "`python scripts/train_cross_encoder.py`, or copy the trained folder there."
        )
    tokenizer, model = cross_encoder
    return fit_probabilities(job_description, masked_texts, model, tokenizer, chunked=True)


def _known_scores(scores: dict) -> dict[str, float]:
    """The scores without the unknown (None) ones."""
    known = {}
    for name, value in scores.items():
        if value is not None:
            known[name] = value
    return known


def screen(
    job_description: str,
    resumes: Iterable[ResumeInput],
    top_k: int = 10,
    scorer: str = DEFAULT_SCORER,
) -> ScreeningResult:
    """Score and rank resumes against a job description.

    Args:
        job_description: The job description text pasted by the recruiter.
        resumes: Resumes as ParsedResume objects, plain text strings, file
            paths (pathlib.Path) or open binary files.
        top_k: How many candidates the shortlist keeps.
        scorer: What to rank by: "semantic" (default), "learned" or "hand".

    Returns:
        A ScreeningResult with every candidate sorted best first (rank 1 is
        the best) and ``shortlist`` holding the top ``top_k``. No resumes
        gives an empty result.
    """
    if not job_description or not job_description.strip():
        raise ValueError("job_description must not be empty")
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if scorer not in SCORERS:
        raise ValueError(f"Unknown scorer {scorer!r}; expected one of {list(SCORERS)}")

    resumes = list(resumes)
    if not resumes:
        return ScreeningResult(job_description=job_description, candidates=[], top_k=top_k)

    parsed_resumes = _parse_resumes(resumes)

    # Score the masked text, so names, gender, age etc. cannot affect the ranking.
    masked_texts = []
    for parsed in parsed_resumes:
        masked_texts.append(mask_resume(parsed))

    semantic = semantic_scores(job_description, masked_texts)
    probabilities = _fit_probabilities(job_description, masked_texts)
    wanted_skills = job_skills(job_description)
    wanted_years = required_years(job_description)

    ids = []
    final_scores = []
    components = []
    skill_matches = []
    for i, parsed in enumerate(parsed_resumes):
        skills = skill_match(wanted_skills, parsed.skills)
        scores = _known_scores({
            "semantic": semantic[i],
            # Rounding in the model can push a sure Good Fit just above 1.
            "fit": min(fit_score(probabilities[i]), 1.0),
            "skills": skills["score"],
            "experience": experience_match(wanted_years, parsed.years_experience),
        })
        # The position keeps two files with the same name apart.
        ids.append((parsed.resume_id, i))
        final_scores.append(combine(scores, SCORERS[scorer]))
        components.append(scores)
        skill_matches.append(skills)

    candidates = []
    for position, ((resume_id, i), score) in enumerate(rank(ids, final_scores), start=1):
        candidates.append(
            CandidateResult(
                resume_id=resume_id,
                rank=position,
                score=score,
                fit_label=max(probabilities[i], key=probabilities[i].get),
                fit_probabilities=probabilities[i],
                component_scores=components[i],
                matched_skills=skill_matches[i]["matched"],
                missing_skills=skill_matches[i]["missing"],
                category=classify(parsed_resumes[i].raw_text),
                parsed=parsed_resumes[i],
            )
        )
    return ScreeningResult(
        job_description=job_description,
        candidates=candidates,
        top_k=top_k,
        # is_stub means the resume was parsed without NER.
        ner_used=not any(parsed.is_stub for parsed in parsed_resumes),
    )
