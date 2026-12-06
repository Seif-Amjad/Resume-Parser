"""Check whether skill and experience matching separate the three fit labels.

Run from the repository root, after scripts/prepare_fit_data.py:
    python scripts/eval_matching.py

For each fit label (No Fit, Potential Fit, Good Fit) on train, prints how often
the score is known (the job asks for skills / years) and its average when known.
This is a first look at the two scores, so it uses train and keeps validation
clean for learn_weights.py and eval_ranking.py. Saves results/matching.json.
"""

import json
from pathlib import Path

import pandas as pd

from resumind.parsing.api import parse_text
from resumind.ranking.matching import experience_match, job_skills, required_years, skill_match
from resumind.schema import FIT_LABELS

DATA_DIR = Path("data/processed/fit")  # written by prepare_fit_data.py
RESULTS_FILE = Path("results/matching.json")  # committed


def job_info(df):
    """Wanted skills and required years for each distinct job description."""
    info = {}
    for job in df["job_description"]:
        if job not in info:
            info[job] = (job_skills(job), required_years(job))
    return info


def resume_info(df):
    """Skills and years of experience for each distinct resume."""
    info = {}
    for resume in df["resume"]:
        if resume not in info:
            parsed = parse_text(resume)
            info[resume] = (parsed.skills, parsed.years_experience)
    return info


def summarise(scores):
    """Share of rows with a known score, and the average of the known ones."""
    known = []
    for score in scores:
        if score is not None:
            known.append(score)
    if not known:
        return {"rows": len(scores), "known_share": 0.0, "mean_when_known": None}
    return {
        "rows": len(scores),
        "known_share": round(len(known) / len(scores), 3),
        "mean_when_known": round(sum(known) / len(known), 3),
    }


def main():
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    print(f"Train: {len(train)} pairs")

    jobs = job_info(train)
    resumes = resume_info(train)
    print(f"{len(jobs)} job descriptions, {len(resumes)} resumes")

    skill_scores = {}
    experience_scores = {}
    for label in FIT_LABELS:
        skill_scores[label] = []
        experience_scores[label] = []

    for resume, job, label in zip(train["resume"], train["job_description"], train["label"]):
        wanted, required = jobs[job]
        skills, years = resumes[resume]
        skill_scores[label].append(skill_match(wanted, skills)["score"])
        experience_scores[label].append(experience_match(required, years))

    jobs_with_skills = 0
    jobs_with_years = 0
    for wanted, required in jobs.values():
        if wanted:
            jobs_with_skills += 1
        if required is not None:
            jobs_with_years += 1

    resumes_with_years = 0
    for _, years in resumes.values():
        if years is not None:
            resumes_with_years += 1

    report = {
        "split": f"train ({len(train)} rows)",
        "job_descriptions": len(jobs),
        "jobs_listing_skills": jobs_with_skills,
        "jobs_asking_years": jobs_with_years,
        "resumes": len(resumes),
        "resumes_with_years": resumes_with_years,
        "skills": {},
        "experience": {},
    }
    for label in FIT_LABELS:
        report["skills"][label] = summarise(skill_scores[label])
        report["experience"][label] = summarise(experience_scores[label])

    print(f"Job descriptions listing skills: {jobs_with_skills}/{len(jobs)}")
    print(f"Job descriptions asking for years: {jobs_with_years}/{len(jobs)}")
    print(f"Resumes with years found: {resumes_with_years}/{len(resumes)}")
    print()
    print(f"{'label':15} {'skills known':>13} {'skills mean':>12} {'exp known':>10} {'exp mean':>9}")
    for label in FIT_LABELS:
        s = report["skills"][label]
        e = report["experience"][label]
        print(f"{label:15} {s['known_share']:>13.1%} {s['mean_when_known']:>12} "
              f"{e['known_share']:>10.1%} {e['mean_when_known']:>9}")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
