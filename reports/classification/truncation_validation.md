# Short-CV Truncation Benchmark (Validation Split, n = 248)

| Input length | Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| first 100 words | BiGRU (2-layer) | 0.7540 | 0.7025 | 0.6981 | 0.6937 | 0.7504 |
| first 100 words | DistilBERT (chunked) | 0.7984 | 0.7795 | 0.7779 | 0.7600 | 0.7909 |
| first 250 words | BiGRU (2-layer) | 0.7944 | 0.7405 | 0.7381 | 0.7297 | 0.7844 |
| first 250 words | DistilBERT (chunked) | 0.8105 | 0.7814 | 0.7809 | 0.7711 | 0.8001 |
| full resume | BiGRU (2-layer) | 0.8347 | 0.7879 | 0.7852 | 0.7762 | 0.8268 |
| full resume | DistilBERT (chunked) | 0.7823 | 0.7745 | 0.7370 | 0.7380 | 0.7766 |

DistilBERT outperforms BiGRU on short CVs (100 and 250 words), while BiGRU is stronger on full resumes.
