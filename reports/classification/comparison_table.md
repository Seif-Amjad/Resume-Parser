# Category Classifier Comparison

| Model | Split | Rows | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | validation | 248 | 0.6573 | 0.6644 | 0.6210 | 0.6131 | 0.6418 |
| RNN (2-layer, tanh) | validation | 248 | 0.6371 | 0.6020 | 0.5868 | 0.5782 | 0.6276 |
| BiGRU (2-layer) | validation | 248 | 0.8347 | 0.7879 | 0.7852 | 0.7762 | 0.8268 |
| DistilBERT (chunked) | validation | 248 | 0.7823 | 0.7745 | 0.7370 | 0.7380 | 0.7766 |
| TF-IDF + LogReg | test | 249 | 0.6506 | 0.6661 | 0.6088 | 0.5941 | 0.6264 |
| RNN (2-layer, tanh) | test | 249 | 0.6466 | 0.5986 | 0.6331 | 0.5987 | 0.6365 |
| BiGRU (2-layer) | test | 249 | 0.8554 | 0.8151 | 0.8273 | 0.8127 | 0.8506 |
| DistilBERT (chunked) | test | 249 | 0.8394 | 0.8470 | 0.8210 | 0.8254 | 0.8374 |
