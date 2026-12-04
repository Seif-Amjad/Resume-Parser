# Data

Datasets are **not committed** to git (they are large, and their licences
may not allow redistribution). Download them into the folders below.

```
data/
├── raw/         # original downloads, never edited by hand
└── processed/   # outputs of our scripts (cleaned text, BIO tags, splits)
```

| Use | Dataset | Owner | Where to get it |
|---|---|---|---|
| Resume → job category | Kaggle "Resume Dataset" (snehaanbhawal) | Abdelrahman | Kaggle |
| Resume + job description → fit | `resume-job-description-fit` | saif | Hugging Face |
| Entity extraction (NER) | Kaggle "Resume Entities for NER" (DataTurks) | Ahmed | Kaggle |
| Real-world test set | Our own 30–50 hand-annotated resumes | everyone | built by us |

## Skills vocabulary (Ahmed)

`resumind/parsing/skills_vocab.json` is a hand-curated list of skills and
aliases compiled for Resumind. It is not copied from ESCO, O*NET or another
external taxonomy.

## Category dataset (Abdelrahman)

Kaggle id: `snehaanbhawal/resume-dataset` (2,484 resumes, 24 categories,
CC0). Download and prepare it with:

```
python scripts/download_category_data.py
python scripts/prepare_category_data.py
```

The download is public, so no Kaggle token is needed. It lands in
`data/raw/resume-dataset/Resume.csv` (gitignored). The prepare script cleans
the text, removes duplicate resumes, makes a stratified 80/10/10 split with
seed 42, writes `data/processed/category/{train,validation,test}.csv`
(gitignored), and saves the committed split file
[`splits/category_split.json`](splits/category_split.json). That file records
the dataset SHA-256 and the row IDs in each split, so a different CSV cannot
silently reuse the same split. It also writes label names to
`resumind/classification/artifacts/label_names.json` and EDA statistics to
`reports/classification/eda.json`. To make a new split, delete the split file
and run the prepare script again.

## Fit dataset (saif)

Hugging Face id: `cnamuangtoun/resume-job-description-fit` (train 6,241 /
test 1,759 pairs; labels No Fit, Potential Fit, Good Fit; no license is
stated on the dataset page). It is pinned to revision
`08978e21714984bb417547d2c0f9b477f5298163` (25 Jul 2024), so the saved row
indices below always point to the same rows. Prepare it with:

```
python scripts/prepare_fit_data.py
```

This downloads into `data/raw/`, writes `data/processed/fit/{train,validation,test}.parquet`
and saves the validation row indices to
[`data/splits/fit_validation_indices.json`](splits/fit_validation_indices.json).
That small file **is committed**, so everyone uses exactly the same split:
when it exists, the script loads it instead of recomputing. To make a new
split, delete the file and run the script again.
Validation is 10% of the original train split, made with
`StratifiedGroupKFold` (seed 42): stratified by label and grouped by job
description, so no job description is in both train and validation.

## NER dataset (Ahmed)

Kaggle id: `dataturks/resume-entities-for-ner` (220 resumes, 10 entity
labels). Download it with the Kaggle CLI:

```
kaggle datasets download -d dataturks/resume-entities-for-ner -p data/raw --unzip
```

or download the file manually from
<https://www.kaggle.com/datasets/dataturks/resume-entities-for-ner>. The
script expects it at `data/raw/Entity Recognition in Resumes.json`
(gitignored). Then prepare it with:

```
python scripts/prepare_ner_data.py
```

The labels are Name, Email Address, Location, Designation, Companies worked
at, College Name, Degree, Graduation Year, Skills and Years of Experience.
The loader drops `UNKNOWN`, empty label lists and unmapped labels, and
removes duplicate resumes. Overlapping spans keep the longest one, except
non-`SKILL` entities win over overlapping `SKILL` spans, since DataTurks
skill spans are often paragraph-long and Resumind also extracts skills with
`skills.py`. `PHONE` is found by regex instead of this dataset. DataTurks
marks the last character of a span, so the loader converts that inclusive
`end` to Python's exclusive slice and unescapes HTML entities such as
`&amp;`.

This writes `data/processed/ner/{train,val,test}.jsonl`, `labels.json` and
`stats.json` (all git-ignored). Each JSONL line has `id`, `text`, `tokens`,
`token_spans`, `tags` and `entities`. The split is 80/10/10 by resume,
stratified by each resume's rarest entity label with seed 42, and is frozen in
[`data/splits/ner_split_indices.json`](splits/ner_split_indices.json). That
file records the raw dataset SHA-256 and the resume indices, so a different
JSON export cannot silently reuse the same split. It **is committed**, so
everyone uses the same resumes; delete it to make a new split.

## Rules

Rules for every split: fixed random seed, stratified by label, and the
test set is used once, at the end. Cite every dataset in the report.
