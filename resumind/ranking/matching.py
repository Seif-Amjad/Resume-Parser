"""Skill and experience matching between a job description and a resume.

Skills come from Ahmed's skills dictionary (resumind.parsing.skills), so the
job description and the resume use the same canonical names. Years come from
his years-of-experience regex (resumind.parsing.rules).

A score is None when it is unknown: the job description does not ask for
skills or years, or the resume's years could not be found. Nobody is
punished for something we cannot check.
"""

import re

from resumind.parsing.rules import extract_years_experience
from resumind.parsing.skills import extract_skills

# "3-5 years of experience", "2 to 4 yrs relevant experience": we keep the lower number.
_RANGE_RE = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:-|–|to)\s*\d{1,2}\s*\+?\s*(?:years?|yrs?)\s+"
    r"(?:of\s+)?(?:\w+\s+)?(?:experience|exp)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d{1,2}(?:\.\d)?")


def job_skills(job_description):
    """Canonical skills the job description asks for, sorted."""
    skills, _ = extract_skills(job_description)
    return skills


def skill_match(wanted_skills, resume_skills):
    """Matched and missing skills, and the share of wanted skills the resume has."""
    if not wanted_skills:
        return {"matched": [], "missing": [], "score": None}

    resume_set = set(resume_skills)
    matched = []
    missing = []
    for skill in wanted_skills:
        if skill in resume_set:
            matched.append(skill)
        else:
            missing.append(skill)

    score = round(len(matched) / len(wanted_skills), 4)
    return {"matched": matched, "missing": missing, "score": score}


def _inside(start, end, spans):
    for span_start, span_end in spans:
        if span_start <= start and end <= span_end:
            return True
    return False


def required_years(job_description):
    """Years of experience the job asks for, or None if it does not say.

    A range like "3-5 years" counts as 3. With several requirements we take
    the largest, the same rule the resume parser uses.
    """
    values = []
    range_spans = []
    for match in _RANGE_RE.finditer(job_description):
        values.append(float(match.group(1)))
        range_spans.append(match.span())

    # Only phrase matches come back as entities, not dates in the text.
    _, entities = extract_years_experience(job_description)
    for entity in entities:
        if _inside(entity.start, entity.end, range_spans):
            continue
        values.append(float(_NUMBER_RE.search(entity.text).group()))

    if not values:
        return None
    return max(values)


def experience_match(required, candidate_years):
    """Candidate's years divided by the required years, capped at 1.

    None when either side is unknown: most resumes do not state their years
    in a form the parser can find, so missing years are not counted as 0.
    """
    if required is None or candidate_years is None:
        return None
    if required <= 0:
        return 1.0
    return round(min(candidate_years / required, 1.0), 4)
