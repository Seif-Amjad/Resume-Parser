# ResuMind module interfaces

This is the contract between the three workstreams. The code version is
[`resumind/schema.py`](../resumind/schema.py); if this page and the code ever
disagree, the code wins and this page gets fixed.

Each part ships as a **stub** first (a stand-in with the right inputs and
outputs but simple insides, marked `is_stub=True`). Each owner replaces the
inside of their own stub. **Function names, arguments and return types stay
the same**, so nobody else's code has to change.

| Function | Owner | File | Returns |
|---|---|---|---|
| `parse(file)` | Ahmed | `resumind/parsing/api.py` | `ParsedResume` |
| `parse_text(text, resume_id=None)` | Ahmed | `resumind/parsing/api.py` | `ParsedResume` |
| `classify(text)` | Abdelrahman | `resumind/classification/api.py` | `CategoryPrediction` |
| `screen(job_description, resumes, top_k=10, scorer="semantic")` | saif | `resumind/pipeline.py` | `ScreeningResult` |

Every record has `.to_dict()` (plain, JSON-friendly dict) and
`.from_dict(d)` (rebuild the record).

---

## 1. `parse(file) -> ParsedResume` (Ahmed)

**Input:** a file path (`pathlib.Path` or `str`) or an open binary file
with a `.name` (e.g. Streamlit's `UploadedFile`). Must handle `.pdf`,
`.docx` and `.txt`. `parse_text(text)` does the same for text that is
already extracted.

**Output: `ParsedResume`**

| Field | Type | Meaning |
|---|---|---|
| `resume_id` | `str` | Unique id. Use the file name without extension. |
| `raw_text` | `str` | Full cleaned text. All entity offsets point into this. |
| `source_file` | `str \| None` | Original file name. |
| `sections` | `dict[str, str]` | Section name → text. Use the keys `summary`, `education`, `experience`, `skills`, `projects`, `other`. |
| `name`, `email`, `phone`, `location` | `str \| None` | Contact details (bias masking hides these). |
| `links` | `list[str]` | URLs (LinkedIn, GitHub, portfolio). |
| `skills` | `list[str]` | **Lowercase, normalised** names: `"python"`, `"machine learning"`, no duplicates. |
| `degrees`, `colleges`, `companies`, `designations` | `list[str]` | As found in the text. |
| `graduation_years` | `list[int]` | e.g. `[2021]`. |
| `years_experience` | `float \| None` | Total years of work experience. |
| `entities` | `list[Entity]` | Every labelled span found (see below). |
| `is_stub` | `bool` | `True` until the rule, skills and NER layers are wired. |

**`Entity`** is one labelled piece of text:

| Field | Type | Meaning |
|---|---|---|
| `text` | `str` | The span's text; must equal `raw_text[start:end]`. |
| `label` | `str` | One of `NAME, EMAIL, PHONE, LOCATION, DESIGNATION, COMPANY, COLLEGE, DEGREE, GRADUATION_YEAR, SKILL, YEARS_EXPERIENCE`. |
| `start`, `end` | `int` | Character offsets into `raw_text` (end exclusive). |
| `source` | `str` | `"ner"`, `"regex"` or `"dictionary"`. |
| `confidence` | `float` | 0–1 (use 1.0 for regex / dictionary matches). |

Why offsets and not BIO tags? BIO tags (`B-NAME`, `I-NAME`, `O`) depend on
the tokenizer and stay inside the NER model. Character offsets work for
every model and let bias masking replace exactly the right characters.

**Example** (`ParsedResume.to_dict()`, shortened):

```json
{
  "resume_id": "jane_doe_cv",
  "raw_text": "Jane Doe\njane@mail.com\nData Scientist at Acme ...",
  "source_file": "jane_doe_cv.pdf",
  "sections": {"experience": "Data Scientist at Acme ...", "skills": "Python, SQL"},
  "name": "Jane Doe",
  "email": "jane@mail.com",
  "phone": null,
  "links": [],
  "location": "Cairo",
  "skills": ["python", "sql"],
  "degrees": ["B.Sc. Computer Science"],
  "colleges": ["Cairo University"],
  "graduation_years": [2021],
  "companies": ["Acme"],
  "designations": ["Data Scientist"],
  "years_experience": 3.0,
  "entities": [
    {"text": "Jane Doe", "label": "NAME", "start": 0, "end": 8, "source": "ner", "confidence": 0.97},
    {"text": "jane@mail.com", "label": "EMAIL", "start": 9, "end": 22, "source": "regex", "confidence": 1.0}
  ],
  "is_stub": false
}
```

---

## 2. `classify(text) -> CategoryPrediction` (Abdelrahman)

**Input:** the resume's `raw_text`.

| Field | Type | Meaning |
|---|---|---|
| `label` | `str` | Predicted category, spelled exactly as in the Kaggle dataset's category column. |
| `confidence` | `float` | Probability of `label`, 0–1. |
| `probabilities` | `dict[str, float]` | Every category → probability (sums to 1). |
| `is_stub` | `bool` | `False` in the real classifier. |

---

## 3. `screen(job_description, resumes, top_k=10, scorer="semantic") -> ScreeningResult` (saif)

**Input:**
- `job_description`: the job description text.
- `resumes`: a list where each item is a `ParsedResume`, a **plain text
  string**, a `pathlib.Path`, or an open binary file. (A `str` is always
  treated as resume text, never as a path; wrap paths in `Path(...)`.)
- `top_k`: shortlist size.
- `scorer`: what to rank by. `"semantic"` (default, best NDCG@10 on
  validation), `"learned"` or `"hand"` (weighted mixes of all four scores).

An empty list of resumes gives an empty result. An empty job description
raises `ValueError`.

**Trained models:** `screen` looks in `models/cross_encoder` and
`models/bilstm_crf` first, then on Hugging Face Hub (`HUB_NAMES` in `resumind/model_loading.py`,
empty until the models are uploaded). Without the cross-encoder it raises
`FileNotFoundError`. Without the LSTM it warns and uses the rules only,
so names and locations are not masked.

**Hiding names:** the LSTM finds the names and locations, because it found more
names than DistilBERT on validation (`results/name_masking.json`). A name is then
hidden everywhere it appears again in that resume.

**Output: `ScreeningResult`**

| Field | Type | Meaning |
|---|---|---|
| `job_description` | `str` | The input job description. |
| `candidates` | `list[CandidateResult]` | Every resume, sorted best first. |
| `top_k` | `int` | Shortlist size. |
| `shortlist` | property | `candidates[:top_k]`. |
| `is_stub` | `bool` | Always `False` now that the real scorer is used. |
| `ner_used` | `bool` | `False` when any resume was parsed without the NER model, so its name and location were **not masked**. The app should show this. |

**`CandidateResult`**

| Field | Type | Meaning |
|---|---|---|
| `resume_id` | `str` | Same id as the `ParsedResume`. |
| `rank` | `int` | 1 = best. |
| `score` | `float` | Final score, 0–1. |
| `fit_label` | `str` | `"No Fit"`, `"Potential Fit"` or `"Good Fit"`, from the cross-encoder. It can disagree with the rank, which comes from `score`. |
| `fit_probabilities` | `dict[str, float]` | Cross-encoder probabilities per fit label. |
| `component_scores` | `dict[str, float]` | The separate scores: `semantic`, `fit`, `skills`, `experience`. `skills` or `experience` is left out when unknown, e.g. the job asks for no years. |
| `matched_skills`, `missing_skills` | `list[str]` | Job-description skills the resume has / lacks. |
| `category` | `CategoryPrediction \| None` | From `classify`. |
| `parsed` | `ParsedResume \| None` | The parsed resume, for showing fields in the app. |

**Demo usage** (Abdelrahman):

```python
from pathlib import Path
import resumind

result = resumind.screen(job_text, [Path("cv1.txt"), uploaded_file], top_k=5)
for c in result.shortlist:
    print(c.rank, c.resume_id, round(c.score, 2), c.fit_label)
rows = [c.to_dict() for c in result.candidates]   # e.g. for a CSV export
```

---

## Current stub behaviour

| Stub | Does now | Replaced by |
|---|---|---|
| `parse` | Extracts `.pdf`, `.docx` and `.txt` text, cleans it and splits sections. | Ahmed's rule, skills and NER layers |
| `parse_text` | Cleans text, splits sections, runs the regex rules (email, phone, links, graduation years, years of experience) and the skills dictionary. NER fields stay empty and `is_stub=True`. | Ahmed's NER layer |
| `classify` | Always `"Unknown"`, confidence 0. | Abdelrahman's classifier |
