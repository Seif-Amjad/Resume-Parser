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

Rules for every split: fixed random seed, stratified by label, and the
test set is used once, at the end. Cite every dataset in the report.
