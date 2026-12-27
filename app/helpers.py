"""Pure-Python helpers for the Streamlit demo app.

Kept free of ``streamlit`` imports so CI can unit-test CSV/JSON formatting,
KPI summaries, category probability sorting, and sample data directly.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from resumind.schema import CandidateResult, CategoryPrediction, ScreeningResult

SAMPLE_JOB_DESCRIPTION = """Senior Machine Learning & Backend Engineer

We are looking for a software engineer with 3+ years of experience to design
production NLP and backend services.

Required skills:
- Python, SQL, PostgreSQL, Docker, FastAPI or Django
- Machine learning, PyTorch, scikit-learn, NLP
- REST APIs, Git, Linux, AWS

Nice to have: Kubernetes, CI/CD, Transformers, Redis.
"""

SAMPLE_RESUMES: dict[str, str] = {
    "sample_ml_engineer.txt": """Sara Ahmed
sara.ahmed@example.com | +20 100 555 0192 | Cairo, Egypt
Gender: Female

Summary
Machine Learning Engineer with 4 years of experience building NLP pipelines and REST APIs.

Experience
Senior ML Engineer, Acme AI Labs (2022 - Present)
- Built Python FastAPI microservices deployed with Docker and AWS ECS.
- Fine-tuned DistilBERT and Sentence-BERT models in PyTorch and scikit-learn.
- Designed PostgreSQL schemas and optimised SQL queries for high-volume screening.

Education
B.Sc. Computer Science, Cairo University, 2021

Skills
Python, PyTorch, Transformers, scikit-learn, NLP, FastAPI, Docker, AWS, SQL, PostgreSQL, Git, Linux
""",
    "sample_data_analyst.txt": """Omar Hassan
omar.hassan@example.com | +20 111 222 3344 | Giza, Egypt

Summary
Data Analyst with 2 years of experience in reporting, dashboards, and business intelligence.

Experience
Data Analyst, Nile Retail (2023 - Present)
- Wrote SQL queries in PostgreSQL and built weekly KPI dashboards in Power BI and Excel.
- Automated monthly ETL checks with Python and pandas.

Education
B.Sc. Information Systems, Ain Shams University, 2023

Skills
SQL, PostgreSQL, Python, Pandas, Excel, Power BI, Tableau, Data Visualization
""",
    "sample_pastry_chef.txt": """Laila Mansour
laila.mansour@example.com | +20 122 888 7766 | Alexandria, Egypt

Summary
Head Pastry Chef with 7 years of experience managing luxury hotel bakeries.

Experience
Head Pastry Chef, Grand Corniche Hotel (2019 - Present)
- Managed a kitchen team of 12 bakers, menu planning, inventory, and food safety audits.
- Developed seasonal French pastry and chocolate collections for banquets.

Education
Diploma in Culinary Arts, Alexandria Culinary Institute, 2018

Skills
Pastry, Baking, Menu Planning, Food Safety, Kitchen Management, Inventory Control
""",
}

FIT_COLORS = {
    "Good Fit": "#10B981",
    "Potential Fit": "#F59E0B",
    "No Fit": "#EF4444",
}

CSV_COLUMNS = [
    "rank",
    "resume_id",
    "score",
    "fit_label",
    "category",
    "category_confidence",
    "category_is_stub",
    "semantic_score",
    "fit_score",
    "skills_score",
    "experience_score",
    "lexical_score",
    "matched_skills_count",
    "missing_skills_count",
    "matched_skills",
    "missing_skills",
    "years_experience",
    "name",
    "email",
    "phone",
    "location",
    "degrees",
    "colleges",
    "companies",
    "designations",
]


def fit_badge_color(fit_label: str) -> str:
    """Return a hex badge colour for a fit label."""
    return FIT_COLORS.get(fit_label, "#6B7280")


def top_category_probabilities(
    prediction: CategoryPrediction | None,
    *,
    limit: int = 5,
) -> list[tuple[str, float]]:
    """Return the highest-probability ``(label, probability)`` pairs."""
    if prediction is None or not prediction.probabilities:
        return []
    pairs = sorted(
        ((str(label), float(prob)) for label, prob in prediction.probabilities.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return pairs[:limit]


def candidate_to_row(candidate: CandidateResult) -> dict[str, Any]:
    """Flatten one ``CandidateResult`` into a table/CSV-friendly dict."""
    parsed = candidate.parsed
    category = candidate.category
    scores = candidate.component_scores or {}
    return {
        "rank": int(candidate.rank),
        "resume_id": str(candidate.resume_id),
        "score": round(float(candidate.score), 4),
        "fit_label": str(candidate.fit_label),
        "category": category.label if category else "Unknown",
        "category_confidence": round(float(category.confidence), 4) if category else 0.0,
        "category_is_stub": bool(category.is_stub) if category else True,
        "semantic_score": _round_opt(scores.get("semantic")),
        "fit_score": _round_opt(scores.get("fit")),
        "skills_score": _round_opt(scores.get("skills")),
        "experience_score": _round_opt(scores.get("experience")),
        "lexical_score": _round_opt(scores.get("lexical")),
        "matched_skills_count": len(candidate.matched_skills),
        "missing_skills_count": len(candidate.missing_skills),
        "matched_skills": ", ".join(candidate.matched_skills),
        "missing_skills": ", ".join(candidate.missing_skills),
        "years_experience": parsed.years_experience if parsed else None,
        "name": parsed.name if parsed else None,
        "email": parsed.email if parsed else None,
        "phone": parsed.phone if parsed else None,
        "location": parsed.location if parsed else None,
        "degrees": "; ".join(parsed.degrees) if parsed else "",
        "colleges": "; ".join(parsed.colleges) if parsed else "",
        "companies": "; ".join(parsed.companies) if parsed else "",
        "designations": "; ".join(parsed.designations) if parsed else "",
    }


def _round_opt(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def build_shortlist_rows(
    result: ScreeningResult,
    *,
    shortlist_only: bool = True,
) -> list[dict[str, Any]]:
    """Convert either the shortlist or all candidates into flat row dicts."""
    items = result.shortlist if shortlist_only else result.candidates
    return [candidate_to_row(candidate) for candidate in items]


def build_export_csv(
    candidates: list[CandidateResult],
) -> str:
    """Serialise candidates to UTF-8 CSV text for Streamlit's download button."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for candidate in candidates:
        writer.writerow(candidate_to_row(candidate))
    return buffer.getvalue()


def build_export_json(result: ScreeningResult) -> str:
    """Serialise a full ``ScreeningResult`` to formatted JSON."""
    return json.dumps(result.to_dict(), indent=2)


def summarize_screening(
    result: ScreeningResult,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute top-level KPI metrics for the screening results banner."""
    candidates = result.candidates
    fit_counts = {"Good Fit": 0, "Potential Fit": 0, "No Fit": 0}
    for candidate in candidates:
        if candidate.fit_label in fit_counts:
            fit_counts[candidate.fit_label] += 1

    avg_score = (
        round(sum(c.score for c in candidates) / len(candidates), 4)
        if candidates
        else 0.0
    )
    speed = (
        round(len(candidates) / elapsed_seconds, 2)
        if elapsed_seconds and elapsed_seconds > 0
        else None
    )
    return {
        "total_candidates": len(candidates),
        "shortlist_size": len(result.shortlist),
        "good_fit": fit_counts["Good Fit"],
        "potential_fit": fit_counts["Potential Fit"],
        "no_fit": fit_counts["No Fit"],
        "average_score": avg_score,
        "elapsed_seconds": round(elapsed_seconds, 3) if elapsed_seconds is not None else None,
        "resumes_per_second": speed,
        "screen_is_stub": bool(result.is_stub),
    }


def make_text_upload(name: str, text: str) -> io.BytesIO:
    """Wrap plain text as a named binary file accepted by ``resumind.screen()``."""
    stream = io.BytesIO(text.encode("utf-8"))
    stream.name = name
    return stream
