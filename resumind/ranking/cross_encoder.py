"""Cross-encoder for resume / job-description fit (No Fit, Potential Fit, Good Fit).

The job description and resume are read together as one input,
    [CLS] job description [SEP] resume [SEP]
so every word of one text can attend to every word of the other. We start
from cross-encoder/ms-marco-MiniLM-L-6-v2 (trained to judge search
relevance) and replace its 1-output head with a new 3-label head.

Resumes are masked first (personal details hidden), exactly as screen()
does before scoring. The saved model was trained before we had NER, so names
and locations were still visible in its training resumes.

Two ways to score a pair: truncated (the first 512 tokens of job + resume,
as in training) or chunked (the job against each 150-word piece of the
resume, probabilities averaged), so the whole resume is read.
"""

import numpy as np
import pandas as pd

from resumind.masking import mask_resume
from resumind.parsing.api import parse_text
from resumind.ranking.semantic import split_into_chunks
from resumind.schema import FIT_LABELS

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MODEL_DIR = "models/cross_encoder"  # written by scripts/train_cross_encoder.py
# The model reads at most 512 tokens for the job description and resume together.
MAX_LENGTH = 512
# For chunked scoring: about 225 tokens of resume, leaving the rest for the job description.
RESUME_WORDS_PER_CHUNK = 150


def mask_text(resume_text, ner_predictor=None):
    """Resume text as screen() scores it: parsed, then with personal details masked.

    Names and locations are only found with a ner_predictor (load_ner_predictor()).
    """
    use_ner = ner_predictor is not None
    return mask_resume(parse_text(resume_text, use_ner=use_ner, ner_predictor=ner_predictor))


def mask_resumes(df, ner_predictor=None):
    """Copy of df with every resume masked (each distinct resume is masked once)."""
    masked = {}
    for text in df["resume"]:
        if text not in masked:
            masked[text] = mask_text(text, ner_predictor)

    out = df.copy()
    out["resume"] = out["resume"].map(masked)
    return out


def load_model(name_or_path=BASE_MODEL):
    """Tokenizer and model with a 3-label head.

    For the base model the old 1-output head is dropped and a new one is
    made; for a saved fine-tuned model the trained head is loaded.
    """
    # Imported here so that `import resumind` (and CI) does not need torch.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    id2label = {}
    label2id = {}
    for i, label in enumerate(FIT_LABELS):
        id2label[i] = label
        label2id[label] = i

    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        name_or_path,
        num_labels=len(FIT_LABELS),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    return tokenizer, model


def encode_pairs(tokenizer, job_descriptions, resumes):
    """Tokenize (job description, resume) pairs as PyTorch tensors.

    Pairs longer than MAX_LENGTH are cut with longest_first: tokens are
    removed from whichever side is longer, so both keep a fair share.
    """
    return tokenizer(
        list(job_descriptions),
        list(resumes),
        truncation="longest_first",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )


def token_share(tokenizer, job_descriptions, resumes):
    """Average tokens per side before and after cutting each pair to MAX_LENGTH."""
    jobs = list(job_descriptions)
    resumes = list(resumes)

    # Full lengths, before any cutting (verbose=False hides the "too long" warning).
    job_full = tokenizer(jobs, add_special_tokens=False, verbose=False)["input_ids"]
    resume_full = tokenizer(resumes, add_special_tokens=False, verbose=False)["input_ids"]

    encoded = tokenizer(jobs, resumes, truncation="longest_first", max_length=MAX_LENGTH)

    totals = {"job_full": 0, "job_kept": 0, "resume_full": 0, "resume_kept": 0}
    pairs_cut = 0
    for i in range(len(jobs)):
        # sequence_ids marks each token: 0 = job description, 1 = resume, None = special token.
        sides = encoded.sequence_ids(i)
        totals["job_full"] += len(job_full[i])
        totals["job_kept"] += sides.count(0)
        totals["resume_full"] += len(resume_full[i])
        totals["resume_kept"] += sides.count(1)
        if sides.count(0) + sides.count(1) < len(job_full[i]) + len(resume_full[i]):
            pairs_cut += 1

    n = len(jobs)
    return {
        "pairs": n,
        "pairs_cut": pairs_cut,
        "job_tokens_full": round(totals["job_full"] / n, 1),
        "job_tokens_kept": round(totals["job_kept"] / n, 1),
        "resume_tokens_full": round(totals["resume_full"] / n, 1),
        "resume_tokens_kept": round(totals["resume_kept"] / n, 1),
    }


def class_weights(label_ids):
    """Loss weight per label: total / (number of labels * count), so rarer labels count more."""
    counts = np.bincount(label_ids, minlength=len(FIT_LABELS))
    weights = []
    for count in counts:
        weights.append(round(len(label_ids) / (len(FIT_LABELS) * int(count)), 4))
    return weights


def make_batches(df, batch_size, shuffle=False, seed=0):
    """Row positions of df in groups of batch_size, shuffled with a fixed seed if asked."""
    order = np.arange(len(df))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)

    batches = []
    for start in range(0, len(order), batch_size):
        batches.append(order[start:start + batch_size])
    return batches


def predict_probabilities(model, tokenizer, df, batch_size=32):
    """Probability of each fit label (FIT_LABELS order) for every row of df, in order."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    results = []
    with torch.no_grad():
        for batch in make_batches(df, batch_size):
            rows = df.iloc[batch]
            inputs = encode_pairs(tokenizer, rows["job_description"], rows["resume"]).to(device)
            logits = model(**inputs).logits
            results.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(results)


def probabilities_to_labels(probabilities):
    """The most likely fit label for each row of probabilities."""
    labels = []
    for row in probabilities:
        labels.append(FIT_LABELS[int(np.argmax(row))])
    return labels


def expand_to_chunks(df, words_per_chunk=RESUME_WORDS_PER_CHUNK):
    """One row per (job description, resume piece); row_id is the position of the pair in df."""
    jobs = []
    pieces = []
    row_ids = []
    for row_id, (job, resume) in enumerate(zip(df["job_description"], df["resume"])):
        chunks = split_into_chunks(resume, words_per_chunk)
        if not chunks:
            # An empty resume still gets one score.
            chunks = [""]
        for chunk in chunks:
            jobs.append(job)
            pieces.append(chunk)
            row_ids.append(row_id)
    return pd.DataFrame({"job_description": jobs, "resume": pieces, "row_id": row_ids})


def average_by_row(probabilities, row_ids, n_rows):
    """Average the probabilities of each pair's pieces into one row per pair."""
    totals = np.zeros((n_rows, probabilities.shape[1]))
    counts = np.zeros(n_rows)
    for row_probabilities, row_id in zip(probabilities, row_ids):
        totals[row_id] += row_probabilities
        counts[row_id] += 1
    return totals / counts.reshape(-1, 1)


def chunked_probabilities(model, tokenizer, df, words_per_chunk=RESUME_WORDS_PER_CHUNK):
    """Like predict_probabilities, but reads the whole resume: score the job against each piece, then average."""
    pieces = expand_to_chunks(df, words_per_chunk)
    probabilities = predict_probabilities(model, tokenizer, pieces)
    return average_by_row(probabilities, pieces["row_id"], len(df))


def fit_probabilities(job_description, resume_texts, model, tokenizer, chunked=False):
    """Fit-label probabilities for each resume, e.g. {"No Fit": 0.2, "Potential Fit": 0.5, "Good Fit": 0.3}.

    resume_texts should already be masked, as screen() masks resumes before scoring.
    """
    df = pd.DataFrame({
        "job_description": [job_description] * len(resume_texts),
        "resume": list(resume_texts),
    })
    if chunked:
        probabilities = chunked_probabilities(model, tokenizer, df)
    else:
        probabilities = predict_probabilities(model, tokenizer, df)

    results = []
    for row in probabilities:
        result = {}
        for label, probability in zip(FIT_LABELS, row):
            result[label] = float(probability)
        results.append(result)
    return results
