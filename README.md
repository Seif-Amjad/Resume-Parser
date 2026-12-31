# ResuMind: Resume Parsing and Screening System

NLP course project #24. ResuMind is an ATS-style (Applicant Tracking
System) tool that reads resumes (PDF, DOCX or text), extracts structured
fields with a neural NER model, classifies each resume into a job
category, and ranks candidates against a job description with an
explainable score. Personal details (name, gender, age, address, contact
info) are masked before scoring to reduce bias.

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
results/             saved scores for parsing, ranking and fairness
reports/             saved scores and figures for the category classifiers
```

## Setup

Requires **Python 3.12**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Trained models

The trained models are too large for git. Download them from
[Hugging Face](https://huggingface.co/Seif-Amjad/resumind-models) (350 MB, no account needed):

```bash
hf download Seif-Amjad/resumind-models --local-dir models
```

This fills the `models/` folder:

| Folder | Used for | Made by |
|---|---|---|
| `models/bilstm_crf/` | finding names and other entities | `scripts/train_bilstm_crf.py` |
| `models/cross_encoder/` | fit label and fit score | `scripts/train_cross_encoder.py` |
| `models/distilbert_category/` | job category | `scripts/train_category_distilbert.py` |

`models/bigru_category/` is used for the category if DistilBERT is missing.
[`data/README.md`](data/README.md) explains how to get the datasets and
[`scripts/README.md`](scripts/README.md) lists every script.

## Demo app

```bash
streamlit run app/streamlit_app.py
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
[`docs/INTERFACES.md`](docs/INTERFACES.md).

## Results

The course models and where we use them:

| Model | Task |
|---|---|
| RNN, GRU | job category |
| HMM, LSTM | entity extraction |
| Transformer | job category, entity extraction, ranking |

**Job category** (249 test resumes, 24 categories):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 0.651 | 0.594 |
| RNN | 0.647 | 0.599 |
| BiGRU | 0.855 | 0.813 |
| DistilBERT | 0.839 | 0.825 |

**Entity extraction** (21 test resumes, 10 labels):

| Model | Micro-F1 | Macro-F1 |
|---|---:|---:|
| HMM | 0.326 | 0.344 |
| DistilBERT | 0.408 | 0.415 |
| BiLSTM-CRF | 0.445 | 0.474 |

**Ranking** (NDCG@10, 26 validation jobs and 71 test jobs):

| Scorer | Validation | Test |
|---|---:|---:|
| Random order | 0.603 | 0.585 |
| Cross-encoder fit score | 0.670 | 0.701 |
| Learned weights | 0.755 | 0.739 |
| Sentence-BERT similarity (default) | 0.804 | 0.730 |

We picked the default on validation. On the test set it is about equal to the
learned weights.

**Fit label** (1,759 test pairs):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Always "No Fit" | 0.487 | 0.218 |
| Sentence-BERT baseline | 0.413 | 0.378 |
| Cross-encoder | 0.433 | 0.347 |

The fit label is weak, so the app shows it as a hint and does not rank by it.

**Fairness:** changing only the name moved 31.8% of the ranks without masking
and 0.2% with it (`results/fairness.json`).

## Datasets and citations

Datasets:

- Job categories: [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (Kaggle)
- Entities: [Resume Entities for NER](https://www.kaggle.com/datasets/dataturks/resume-entities-for-ner) (DataTurks, Kaggle)
- Fit: [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (Hugging Face)

Pretrained models we started from (Hugging Face):

- `distilbert-base-uncased` (job category) and `distilbert-base-cased` (entities)
- `sentence-transformers/all-MiniLM-L6-v2` (similarity) and `sentence-transformers/all-mpnet-base-v2` (baseline)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (fit)
