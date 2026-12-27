# ResuMind: Resume Parsing and Screening System

NLP course project #24. ResuMind is an ATS-style (Applicant Tracking
System) tool that reads resumes (PDF, DOCX or text), extracts structured
fields with a neural NER model, classifies each resume into a job
category, and ranks candidates against a job description with an
explainable score. Personal details (name, gender, age, address, contact
info) are masked before scoring to reduce bias.

> Status: project skeleton. Sections marked *TODO* are filled in as the
> work lands.

## Team and ownership

| Member | Workstream | Code location |
|---|---|---|
| saif (lead) | Screening and ranking engine, bias masking, integration | `resumind/ranking/` |
| Ahmed | Document parsing and NER | `resumind/parsing/` |
| Abdelrahman | Job category classifier, evaluation, demo app | `resumind/classification/`, `app/` |

## Pipeline

```
resume file -> text extraction -> NER + rules -> bias masking -> screening + ranking -> shortlist
                             \-> category classifier ------------------------------/
```

## Repository layout

```
resumind/            Python package
  parsing/           text extraction, regex rules, NER        (Ahmed)
  classification/    job category classifier                  (Abdelrahman)
  ranking/           SBERT, cross-encoder, scoring, metrics   (saif)
  schema.py          shared data records passed between modules
  masking.py         bias masking of personal details before scoring (saif)
  pipeline.py        screen(job_description, resumes) entry point (saif)
app/                 Streamlit demo                           (Abdelrahman)
docs/                interface contract and other documentation
data/                datasets (not committed; see data/README.md)
notebooks/           exploration and training notebooks
scripts/             command-line scripts for data, training, evaluation
tests/               pytest unit tests (run in CI on every push)
```

## Setup

Requires **Python 3.12**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                 # all tests
pytest -m "not slow"   # fast tests only (what CI runs)
```

Tests that need model downloads or torch are marked `@pytest.mark.slow`.
GitHub Actions runs the fast tests on every push and pull request.

## Usage

```python
from pathlib import Path
import resumind

result = resumind.screen(job_text, [Path("cv1.txt"), "plain resume text ..."], top_k=5)
for c in result.shortlist:
    print(c.rank, c.resume_id, round(c.score, 2), c.fit_label)
```

The data passed between modules is defined in
[`resumind/schema.py`](resumind/schema.py) and explained in
[`docs/INTERFACES.md`](docs/INTERFACES.md). `screen` needs the trained
cross-encoder in `models/cross_encoder`. Classification is still a **stub**
(`is_stub=True`).

## Results

*TODO*: one table with every baseline next to its neural model.

## Datasets and citations

*TODO*: cite every dataset, pretrained model and paper used.
