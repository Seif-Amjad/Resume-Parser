# How big should a Sentence-BERT chunk be?

Sentence-BERT models only read a fixed number of tokens (word pieces) per
input. Anything after that is silently cut off. Resumes are long, so
`resumind/ranking/semantic.py` splits each text into chunks of N words,
embeds every chunk and averages the vectors. N must be small enough that a
chunk fits in the model's token limit.

## Method

- Texts: the 922 distinct resumes and job descriptions in the train and
  validation splits of the fit dataset (`data/processed/fit/`).
- Each text was split into N-word chunks with `split_into_chunks`, then
  tokenized with the model's own tokenizer, counting the 2 special tokens
  (`[CLS]`/`[SEP]` or `<s>`/`</s>`) the model adds.
- "Over limit" is the share of chunks longer than the limit. "Text cut
  off" is the share of all tokens beyond the limit, i.e. never read.
- Measured on 4 Dec 2026.

## Results

**all-MiniLM-L6-v2** (limit 256 tokens, our default model)

| Words per chunk | Chunks | Median tokens | 90th percentile | Max | Over limit | Text cut off |
|---|---|---|---|---|---|---|
| 200 | 3,292 | 292 | 362 | 591 | 74.0% | 16.4% |
| 150 | 4,246 | 221 | 280 | 500 | 20.2% | 3.1% |
| 128 | 4,888 | 189 | 243 | 481 | 6.2% | 0.9% |
| **100** | **6,122** | **149** | **194** | **384** | **0.7%** | **0.1%** |

**all-mpnet-base-v2** (limit 384 tokens, comparison model)

| Words per chunk | Chunks | Median tokens | 90th percentile | Max | Over limit | Text cut off |
|---|---|---|---|---|---|---|
| 200 | 3,292 | 292 | 362 | 591 | 5.4% | 0.7% |
| 150 | 4,246 | 221 | 280 | 500 | 0.2% | 0.1% |
| 128 | 4,888 | 189 | 243 | 481 | 0.0% | 0.0% |
| **100** | **6,122** | **149** | **194** | **384** | **0.0%** | **0.0%** |

(Both models use a similar WordPiece-style vocabulary here, so the token
counts happen to be the same; only the limits differ.)

## Conclusion

The texts average about **1.5 tokens per word** (median 149 tokens for 100
words), more than the usual rule of thumb of about 1.3, because resumes are
full of names like "PostgreSQL" or "scikit-learn" and bullet symbols that
split into several tokens.

Our first choice, 200-word chunks, made MiniLM skip about a sixth of every
text. We now use **100-word chunks**: almost nothing is cut off for either
model, and the total number of tokens processed stays the same, so it is
not slower.
