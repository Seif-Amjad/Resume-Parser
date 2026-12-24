"""Learn the score weights on validation, with 5-fold cross-validation grouped by job description.

Run from the repository root, after train_cross_encoder.py and train_bilstm_crf.py:
    python scripts/learn_weights.py

Steps:
  1. Score every validation pair four ways: semantic (MiniLM) and fit (chunked
     cross-encoder) on the masked resume, skills and experience from the parsed
     resume, exactly as screen() will.
  2. Split validation into 5 folds by job description. For each fold, learn the
     weights on the other 4 folds and score the held-out fold with them, so every
     pair gets a learned score from weights that never saw its job description.
  3. Learn the final weights on all of validation (these go into screen()).

Train is not used: the cross-encoder was trained on it, so its train scores are
too good. The test split is not used here: it is used once, at the end.

Saves results/scoring_weights.json (committed) and
data/processed/fit/validation_scores.parquet (git-ignored), which step 12 reads.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from resumind.model_loading import load_ner_predictor
from resumind.parsing.api import parse_text
from resumind.ranking.cross_encoder import DEFAULT_MODEL_DIR, chunked_probabilities, mask_resumes
from resumind.ranking.cross_encoder import load_model as load_cross_encoder
from resumind.ranking.matching import experience_match, job_skills, required_years, skill_match
from resumind.ranking.scoring import COMPONENTS, HAND_WEIGHTS, combine, fit_score, learn_weights
from resumind.ranking.semantic import DEFAULT_MODEL, embed_text, similarity
from resumind.ranking.semantic import load_model as load_semantic_model
from resumind.schema import FIT_LABELS

DATA_DIR = Path("data/processed/fit")
SCORES_FILE = DATA_DIR / "validation_scores.parquet"  # git-ignored, read by step 12
RESULTS_FILE = Path("results/scoring_weights.json")  # committed
N_FOLDS = 5


def semantic_scores(df):
    """MiniLM similarity for each row (df has masked resumes)."""
    model = load_semantic_model(DEFAULT_MODEL)
    vectors = {}
    scores = []
    for resume, job in zip(df["resume"], df["job_description"]):
        for text in (resume, job):
            if text not in vectors:
                vectors[text] = embed_text(text, model)
        scores.append(similarity(vectors[job], vectors[resume]))
    return scores


def fit_scores(df, device):
    """Chunked cross-encoder fit score for each row (df has masked resumes)."""
    tokenizer, model = load_cross_encoder(DEFAULT_MODEL_DIR)
    model.to(device)
    probabilities = chunked_probabilities(model, tokenizer, df)

    scores = []
    for row in probabilities:
        by_label = {}
        for label, probability in zip(FIT_LABELS, row):
            by_label[label] = float(probability)
        scores.append(fit_score(by_label))
    return scores


def matching_scores(df):
    """Skill and experience scores for each row (df has the raw resumes)."""
    jobs = {}
    for job in df["job_description"]:
        if job not in jobs:
            jobs[job] = (job_skills(job), required_years(job))

    resumes = {}
    for resume in df["resume"]:
        if resume not in resumes:
            parsed = parse_text(resume)
            resumes[resume] = (parsed.skills, parsed.years_experience)

    skills = []
    experience = []
    for resume, job in zip(df["resume"], df["job_description"]):
        wanted, required = jobs[job]
        resume_skills, years = resumes[resume]
        skills.append(skill_match(wanted, resume_skills)["score"])
        experience.append(experience_match(required, years))
    return skills, experience


def job_ids(df):
    """A number for each distinct job description, in order of first appearance."""
    ids = {}
    out = []
    for job in df["job_description"]:
        if job not in ids:
            ids[job] = len(ids)
        out.append(ids[job])
    return out


def cross_validate(rows, labels, groups):
    """Learn weights on 4 folds, score the 5th. Returns (learned scores, fold of each row, fold reports)."""
    learned = [None] * len(rows)
    folds = [None] * len(rows)
    reports = []

    splitter = GroupKFold(n_splits=N_FOLDS)
    splits = splitter.split(np.zeros(len(rows)), labels, groups)
    for fold, (train_index, test_index) in enumerate(splits, start=1):
        fold_rows = []
        fold_labels = []
        for i in train_index:
            fold_rows.append(rows[i])
            fold_labels.append(labels[i])
        weights, coefficients = learn_weights(fold_rows, fold_labels)

        held_out_jobs = set()
        for i in test_index:
            learned[i] = combine(rows[i], weights)
            folds[i] = fold
            held_out_jobs.add(groups[i])

        reports.append({
            "fold": fold,
            "train_rows": len(train_index),
            "held_out_rows": len(test_index),
            "held_out_job_descriptions": len(held_out_jobs),
            "weights": weights,
            "coefficients": coefficients,
        })
    return learned, folds, reports


def weight_stability(reports):
    """Mean, standard deviation, min and max of each weight over the folds."""
    stability = {}
    for name in COMPONENTS:
        values = []
        for report in reports:
            values.append(report["weights"][name])
        stability[name] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }
    return stability


def print_weights(reports, stability, final_weights):
    print()
    print(f"{'weights':12}" + "".join(f"{name:>12}" for name in COMPONENTS))
    print(f"{'hand-set':12}" + "".join(f"{HAND_WEIGHTS[name]:>12.3f}" for name in COMPONENTS))
    for report in reports:
        print(f"{'fold ' + str(report['fold']):12}" + "".join(f"{report['weights'][name]:>12.3f}" for name in COMPONENTS))
    print(f"{'fold mean':12}" + "".join(f"{stability[name]['mean']:>12.3f}" for name in COMPONENTS))
    print(f"{'fold std':12}" + "".join(f"{stability[name]['std']:>12.3f}" for name in COMPONENTS))
    print(f"{'final (all)':12}" + "".join(f"{final_weights[name]:>12.3f}" for name in COMPONENTS))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    validation_raw = pd.read_parquet(DATA_DIR / "validation.parquet")
    print(f"Validation: {len(validation_raw)} pairs, {validation_raw['job_description'].nunique()} job descriptions")
    ner_predictor = load_ner_predictor()
    if ner_predictor is None:
        raise SystemExit("models/bilstm_crf/model.pt not found: run scripts/train_bilstm_crf.py first")
    print("Masking resumes ...")
    validation = mask_resumes(validation_raw, ner_predictor)

    print("Semantic scores (MiniLM) ...")
    semantic = semantic_scores(validation)
    print("Fit scores (chunked cross-encoder) ...")
    fit = fit_scores(validation, device)
    print("Skill and experience scores ...")
    skills, experience = matching_scores(validation_raw)

    rows = []
    for i in range(len(validation)):
        rows.append({"semantic": semantic[i], "fit": fit[i], "skills": skills[i], "experience": experience[i]})
    labels = list(validation["label"])
    groups = list(validation["job_description"])

    learned, folds, reports = cross_validate(rows, labels, groups)
    stability = weight_stability(reports)
    final_weights, final_coefficients = learn_weights(rows, labels)

    hand = []
    for row in rows:
        hand.append(combine(row, HAND_WEIGHTS))

    scores = pd.DataFrame({
        "job_id": job_ids(validation),
        "label": labels,
        "label_id": list(validation["label_id"]),
        "semantic": semantic,
        "fit": fit,
        "skills": skills,
        "experience": experience,
        "hand_score": hand,
        "learned_score": learned,
        "fold": folds,
    })
    scores.to_parquet(SCORES_FILE, index=False)

    report = {
        "split": f"validation ({len(validation)} rows, {len(set(groups))} job descriptions)",
        "folds": N_FOLDS,
        "grouped_by": "job description",
        "target": "Good Fit vs the rest (logistic regression)",
        "components": list(COMPONENTS),
        "hand_weights": HAND_WEIGHTS,
        "final_weights": final_weights,
        "final_coefficients": final_coefficients,
        "fold_weight_stability": stability,
        "per_fold": reports,
        "note": "Weights are the logistic-regression coefficients clipped at 0 and scaled to sum to 1. "
                "Final weights are learned on all of validation and used by screen(); the learned_score "
                "column in validation_scores.parquet comes from the held-out folds. The cross-encoder's "
                "best epoch was also chosen on validation, so its fit scores here are slightly optimistic.",
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_weights(reports, stability, final_weights)
    print(f"\nSaved {RESULTS_FILE} and {SCORES_FILE}")


if __name__ == "__main__":
    main()
