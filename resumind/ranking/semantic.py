"""Sentence-BERT (bi-encoder) similarity between a job description and resumes.

Each text becomes one vector (an embedding). Long texts are split into
chunks of 100 words, because MiniLM only reads 256 tokens at a time; each
chunk is embedded and the chunk vectors are averaged. The score is the
cosine similarity between the job description and each resume.

Why 100 words: our resumes average about 1.5 tokens per word, so 200-word
chunks lost 16% of the text to truncation; 100-word chunks lose 0.1%
(see docs/chunk_token_measurement.md).
"""

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COMPARISON_MODEL = "sentence-transformers/all-mpnet-base-v2"
WORDS_PER_CHUNK = 100

# Loaded models, by name, so each one is loaded only once.
_MODELS = {}


def load_model(name=DEFAULT_MODEL):
    """Load a Sentence-BERT model the first time it is needed, then reuse it."""
    if name not in _MODELS:
        # Imported here so that `import resumind` (and CI) does not need torch.
        from sentence_transformers import SentenceTransformer

        _MODELS[name] = SentenceTransformer(name)
    return _MODELS[name]


def split_into_chunks(text, words_per_chunk=WORDS_PER_CHUNK):
    """Split text into pieces of at most words_per_chunk words."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), words_per_chunk):
        chunks.append(" ".join(words[start:start + words_per_chunk]))
    return chunks


def normalise(vector):
    """Scale a vector to length 1 (a zero vector stays zero)."""
    length = np.linalg.norm(vector)
    if length == 0:
        return vector
    return vector / length


def embed_text(text, model):
    """One length-1 vector for the whole text, or None if the text is empty."""
    chunks = split_into_chunks(text)
    if not chunks:
        return None
    chunk_vectors = model.encode(chunks, normalize_embeddings=True)
    return normalise(np.mean(chunk_vectors, axis=0))


def cosine(a, b):
    """Cosine similarity of two length-1 vectors, which is just their dot product."""
    return float(np.dot(a, b))


def similarity(job_vector, resume_vector):
    """Score from 0 to 1 for two vectors from embed_text (0 if either text was empty)."""
    if job_vector is None or resume_vector is None:
        return 0.0
    score = cosine(job_vector, resume_vector)
    # Below 0 means unrelated, so keep the score between 0 and 1.
    return min(max(score, 0.0), 1.0)


def semantic_scores(job_description, resume_texts, model=None):
    """Similarity (0 to 1) between the job description and each resume, in the same order."""
    if model is None:
        model = load_model()

    job_vector = embed_text(job_description, model)
    scores = []
    for text in resume_texts:
        scores.append(similarity(job_vector, embed_text(text, model)))
    return scores
