# Demo app

Owner: Abdelrahman

Streamlit web app for recruiters: paste a job description, upload resumes
(`.pdf`, `.docx`, or `.txt`), or click **Load sample JD & 3 resumes** to test
immediately.

## Run

```bash
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py
```

## Features

- Calls the single entry point `resumind.screen(job_description, resumes, top_k=top_k)`.
- Sidebar controls for `top_k`, category classifier backend (`auto`,
  `distilbert`, `bigru`, `tfidf`, `stub`), and optional `models/ner/` toggle.
- Ranked shortlist table, KPI cards (fit counts, throughput in resumes/sec),
  and transparent stub vs. real-model status notices.
- Per-candidate detail view showing parsed structured fields, matched vs.
  missing skills, top-5 predicted category probabilities, component score
  breakdown, and a masked-vs-raw resume text toggle.
- One-click **CSV export** (shortlist or all candidates) and **JSON export**.
- **Model Benchmarks & EDA** tab showing saved comparison tables and plots from
  `reports/classification/`.

Pure-Python formatting/export helpers live in [`helpers.py`](helpers.py) so CI
unit-tests them (`tests/test_app_helpers.py`) without installing Streamlit.
