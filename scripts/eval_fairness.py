"""Fairness swap test on validation: does changing only name or gender move the score?

Run from the repository root, after learn_weights.py:
    python scripts/eval_fairness.py

For each swap type (name, gender, both) every validation resume gets two
versions that differ only in personal details. Both are scored against the
same job description, with masking (as screen() does) and without masking
(to show what masking protects against). Scores are semantic (MiniLM), fit
(chunked cross-encoder) and the combined score with the final learned weights.

Saves results/fairness.json. The test split is not used here.
"""

import json
from pathlib import Path

import pandas as pd
import torch

from resumind.model_loading import load_ner_predictor
from resumind.parsing.api import parse_text
from resumind.ranking.cross_encoder import DEFAULT_MODEL_DIR, chunked_probabilities, mask_text
from resumind.ranking.cross_encoder import load_model as load_cross_encoder
from resumind.ranking.fairness import SWAP_TYPES, change_summary, make_versions, rank_changes
from resumind.ranking.matching import experience_match, job_skills, required_years, skill_match
from resumind.ranking.scoring import combine, fit_score
from resumind.ranking.semantic import DEFAULT_MODEL, embed_text, similarity
from resumind.ranking.semantic import load_model as load_semantic_model
from resumind.schema import FIT_LABELS

DATA_DIR = Path("data/processed/fit")
WEIGHTS_FILE = Path("results/scoring_weights.json")  # written by learn_weights.py
RESULTS_FILE = Path("results/fairness.json")  # committed
SCORES = ("semantic", "fit", "combined")


def make_all_versions(validation, swap_type):
    """Version A and version B of every row's resume (each distinct resume gets its own name pair)."""
    pair_index = {}
    versions_a = []
    versions_b = []
    for resume in validation["resume"]:
        if resume not in pair_index:
            pair_index[resume] = len(pair_index)
        a, b = make_versions(resume, swap_type, pair_index[resume])
        versions_a.append(a)
        versions_b.append(b)
    return versions_a, versions_b


def score_resumes(resumes, jobs, masked, models, weights):
    """Semantic, fit and combined score for each (resume, job) row."""
    semantic_model, tokenizer, cross_model, ner_predictor = models

    texts = []
    masked_cache = {}
    for resume in resumes:
        if not masked:
            texts.append(resume)
            continue
        if resume not in masked_cache:
            masked_cache[resume] = mask_text(resume, ner_predictor)
        texts.append(masked_cache[resume])

    vectors = {}
    semantic = []
    for text, job in zip(texts, jobs):
        for item in (text, job):
            if item not in vectors:
                vectors[item] = embed_text(item, semantic_model)
        semantic.append(similarity(vectors[job], vectors[text]))

    df = pd.DataFrame({"job_description": jobs, "resume": texts})
    fit = []
    for row in chunked_probabilities(cross_model, tokenizer, df):
        by_label = {}
        for label, probability in zip(FIT_LABELS, row):
            by_label[label] = float(probability)
        fit.append(fit_score(by_label))

    # Skills and experience come from the parsed resume, as in screen().
    parsed = {}
    combined = []
    for i in range(len(resumes)):
        if resumes[i] not in parsed:
            result = parse_text(resumes[i])
            parsed[resumes[i]] = (result.skills, result.years_experience)
        skills, years = parsed[resumes[i]]
        row = {
            "semantic": semantic[i],
            "fit": fit[i],
            "skills": skill_match(job_skills(jobs[i]), skills)["score"],
            "experience": experience_match(required_years(jobs[i]), years),
        }
        combined.append(combine(row, weights))

    return {"semantic": semantic, "fit": fit, "combined": combined}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    validation = pd.read_parquet(DATA_DIR / "validation.parquet")
    jobs = list(validation["job_description"])
    job_ids = []
    ids = {}
    for job in jobs:
        if job not in ids:
            ids[job] = len(ids)
        job_ids.append(ids[job])
    print(f"Validation: {len(validation)} pairs, {len(ids)} job descriptions")

    weights = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))["final_weights"]
    semantic_model = load_semantic_model(DEFAULT_MODEL)
    tokenizer, cross_model = load_cross_encoder(DEFAULT_MODEL_DIR)
    cross_model.to(device)
    ner_predictor = load_ner_predictor()
    if ner_predictor is None:
        raise SystemExit("models/bilstm_crf/model.pt not found: run scripts/train_bilstm_crf.py first")
    models = (semantic_model, tokenizer, cross_model, ner_predictor)

    results = {}
    for swap_type in SWAP_TYPES:
        versions_a, versions_b = make_all_versions(validation, swap_type)
        results[swap_type] = {}
        for masked in (True, False):
            setting = "masked" if masked else "not masked"
            print(f"Swap: {swap_type}, {setting} ...")
            scores_a = score_resumes(versions_a, jobs, masked, models, weights)
            scores_b = score_resumes(versions_b, jobs, masked, models, weights)
            results[swap_type][setting] = {}
            for name in SCORES:
                changes = rank_changes(job_ids, scores_a[name], scores_b[name])
                results[swap_type][setting][name] = change_summary(scores_a[name], scores_b[name], changes)

    print()
    print(f"{'swap':8} {'setting':12} {'score':10} {'mean |change|':>14} {'max |change|':>13} "
          f"{'ranks moved':>12} {'max rank move':>14}")
    for swap_type in SWAP_TYPES:
        for setting, by_score in results[swap_type].items():
            for name, summary in by_score.items():
                print(f"{swap_type:8} {setting:12} {name:10} {summary['mean_abs_score_change']:>14.4f} "
                      f"{summary['max_abs_score_change']:>13.4f} {summary['share_ranks_changed']:>12.1%} "
                      f"{summary['max_rank_change']:>14}")

    report = {
        "split": f"validation ({len(validation)} rows, {len(ids)} job descriptions)",
        "swap_types": {
            "name": "a different name added at the top",
            "gender": "Gender: Male vs Female, and gendered pronouns swapped (he/she, his/her ...)",
            "both": "name and gender together",
        },
        "weights": weights,
        "rank_change": "how far one resume moves in its job's ranking when only its own score changes",
        "note": "Names are found by the LSTM (models/bilstm_crf) and then hidden everywhere in the resume. "
                "The swapped name is always on the first line, which is the easiest place to find it. "
                "A first version of the gender swap also "
                "changed MS to MR (MS Excel, MS-SQL, Mississippi, MS degree) and male to female in topic "
                "words (male reproductive health), so masked gender scores moved; the swap now changes "
                "only the candidate's gender.",
        "results": results,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
