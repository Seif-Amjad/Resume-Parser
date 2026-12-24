# Real-World Hand-Labelled Evaluation Guide

Per `PLAN.md`, Team #24 builds a small held-out real-world evaluation set of
**30–50 resumes** (15 annotated by each member: saif, Ahmed, Abdelrahman).
Never commit private un-anonymised resumes into Git.

## Manifest format (`data/real_world/labels.jsonl`)

Put one JSON object per line. Relative `resume_file` paths resolve relative to
the manifest directory.

```json
{"job_id": "jd-01", "job_description": "Hiring a Python backend engineer with Django, PostgreSQL, and Docker (3+ years).", "resume_file": "resumes/cv_01.pdf", "gold_category": "INFORMATION-TECHNOLOGY", "gold_fit": "Good Fit", "gold_skills": ["python", "django", "postgresql", "docker"]}
{"job_id": "jd-01", "job_description": "Hiring a Python backend engineer with Django, PostgreSQL, and Docker (3+ years).", "resume_file": "resumes/cv_02.docx", "gold_category": "SALES", "gold_fit": "No Fit", "gold_skills": ["salesforce", "crm"]}
```

## Field reference

| Field | Required | Allowed values |
|---|---|---|
| `job_id` | Yes | Any stable string grouping candidates for the same vacancy |
| `job_description` | Yes | Full vacancy description text |
| `resume_file` or `resume_text` | Yes | Path to `.pdf`/`.docx`/`.txt` OR inline text |
| `resume_id` | No | Optional override when using `resume_text` |
| `gold_category` | No | Exact spelling from `resumind/classification/artifacts/label_names.json` |
| `gold_fit` | No | `"No Fit"`, `"Potential Fit"`, or `"Good Fit"` |
| `gold_skills` | No | Lowercase normalised skills matching `resumind/parsing/skills_vocab.json` |

## Running the evaluation

```bash
python scripts/eval_end_to_end.py --manifest data/real_world/labels.jsonl
```

Output is saved to `reports/evaluation/end_to_end.json` including throughput
(`resumes_per_second`), category accuracy/macro-F1, fit accuracy/macro-F1,
skill micro-F1, and ranking metrics (`P@K`, `NDCG@K`, `MRR`).

To smoke-test the pipeline immediately before the real-world set is labelled:

```bash
python scripts/eval_end_to_end.py --benchmark-category-sample 20
```
