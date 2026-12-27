"""Pure-Python text tokenization, vocabulary, and padding helpers for the BiGRU model.

Kept free of ``torch`` imports so fast unit tests in CI can cover every helper
without installing PyTorch.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from resumind.classification.data import clean_text

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

DEFAULT_MAX_VOCAB = 25_000
DEFAULT_MIN_FREQ = 2
DEFAULT_MAX_TOKENS = 1_024

# Keeps programming terms like C++, C#, .NET, node.js and hyphenated skills intact.
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*")


def tokenize_words(text: object) -> list[str]:
    """Clean and lowercase text into word/skill tokens."""
    cleaned = clean_text(text).lower()
    if not cleaned:
        return []
    return [token.rstrip(".-") for token in _WORD_RE.findall(cleaned) if token.rstrip(".-")]


def build_vocab(
    texts: Sequence[object],
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
    min_freq: int = DEFAULT_MIN_FREQ,
) -> dict[str, int]:
    """Build a deterministic token-to-ID mapping reserved with ``<pad>`` and ``<unk>``."""
    if max_vocab < 2:
        raise ValueError(f"max_vocab must be at least 2, got {max_vocab}")
    if min_freq < 1:
        raise ValueError(f"min_freq must be at least 1, got {min_freq}")

    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize_words(text))

    vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    # Sort by descending frequency, then alphabetically for reproducible IDs.
    candidates = sorted(
        ((token, freq) for token, freq in counts.items() if freq >= min_freq),
        key=lambda item: (-item[1], item[0]),
    )
    limit = max_vocab - len(vocab)
    for token, _ in candidates[:limit]:
        vocab[token] = len(vocab)
    return vocab


def encode_text(
    text: object,
    vocab: dict[str, int],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[int]:
    """Convert one resume into token IDs, guaranteeing at least one token for RNN packing."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")

    tokens = tokenize_words(text)[:max_tokens]
    if not tokens:
        return [UNK_ID]
    return [vocab.get(token, UNK_ID) for token in tokens]


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    *,
    pad_id: int = PAD_ID,
) -> tuple[list[list[int]], list[int]]:
    """Right-pad variable-length token-ID lists and return ``(padded, lengths)``."""
    if not sequences:
        raise ValueError("sequences must not be empty")

    lengths = [len(seq) for seq in sequences]
    if any(length < 1 for length in lengths):
        raise ValueError("Every sequence must contain at least one token")

    max_len = max(lengths)
    padded = [list(seq) + [pad_id] * (max_len - len(seq)) for seq in sequences]
    return padded, lengths


def save_vocab(vocab: dict[str, int], path: str | Path) -> Path:
    """Persist vocabulary mapping as UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, indent=2) + "\n", encoding="utf-8")
    return path


def load_vocab(path: str | Path) -> dict[str, int]:
    """Load a saved vocabulary mapping and verify reserved token IDs."""
    path = Path(path)
    vocab = {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    if vocab.get(PAD_TOKEN) != PAD_ID or vocab.get(UNK_TOKEN) != UNK_ID:
        raise ValueError(f"Invalid vocabulary reserved tokens in {path}")
    return vocab
