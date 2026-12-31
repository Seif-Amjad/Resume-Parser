# Scripts

Command-line scripts for downloading data, training and evaluating models.
Run each script from the repository root, for example:

```
python scripts/download_category_data.py
python scripts/prepare_category_data.py
python scripts/eda_category_data.py
python scripts/train_category_baseline.py
python scripts/train_category_rnn.py
python scripts/train_category_distilbert.py --epochs 5 --patience 2 --eval-batch-size 16
python scripts/eval_classification.py --include-test
python scripts/eval_end_to_end.py --benchmark-category-sample 20
python scripts/prepare_fit_data.py
python scripts/prepare_ner_data.py
python scripts/train_ner.py
python scripts/eval_ner.py
python scripts/train_bilstm_crf.py
```

## Category classifier & evaluation

- `download_category_data.py` fetches the Kaggle category dataset.
- `prepare_category_data.py` cleans it, writes the saved split, labels and EDA.
- `eda_category_data.py` generates detailed EDA stats (`eda_detailed.json`) and
  three distribution charts under `reports/classification/figures/` (including
  exact DistilBERT token counts vs. the 510 content-token limit).
- `train_category_baseline.py` trains and tunes TF-IDF + Logistic Regression,
  evaluates the validation split, and saves the model, model card and metrics.
  Run `python scripts/train_category_baseline.py --help` for its options. The
  `.joblib` model is generated locally and ignored by Git; rerun the script to
  recreate it.
- `train_category_rnn.py` trains a 2-layer Bidirectional GRU (`--arch gru`,
  default) or a plain 2-layer unidirectional `nn.RNN` (`--arch rnn`) with packed
  variable-length sequences and masked mean+max pooling on the same committed
  split, saving weights to `models/bigru_category/` or `models/rnn_category/`
  (gitignored), the model card and validation metrics.
- `train_category_distilbert.py` fine-tunes `distilbert-base-uncased` on
  overlapping 512-token chunks, averages chunk probabilities per resume, selects
  the best validation epoch, and saves the model, model card and validation
  metrics. The model directory is ignored by Git. Use `--max-train-rows` and
  `--max-validation-rows` for quick smoke tests.
- `eval_classification.py` evaluates all available local models (`tfidf_logreg`,
  `rnn_category`, `bigru_category`, `distilbert_category`) on validation and optionally on the
  held-out test split (`--include-test`), writing comparison tables, per-model
  test JSONs, confusion matrix figures, per-class F1 plots, and
  `error_analysis.json`.
- `eval_classification_truncation.py` compares BiGRU and DistilBERT on validation
  resumes truncated to 100 and 250 words vs. full resumes, saving
  `reports/classification/truncation_validation.{json,md}`.
- `eval_end_to_end.py` evaluates `resumind.screen()` end-to-end on either the
  team's hand-labelled JSONL manifest (`--manifest`) or a quick category test
  sample (`--benchmark-category-sample N`), measuring throughput (resumes/sec)
  plus category, fit, skill, and ranking metrics. See
  [`docs/REAL_WORLD_EVAL_GUIDE.md`](../docs/REAL_WORLD_EVAL_GUIDE.md).

## Ranking

| Script | What it does |
|---|---|
| `prepare_fit_data.py` | Downloads the fit dataset, loads the saved validation split and writes `data/processed/fit/*.parquet`. |
| `prepare_ner_data.py` | Converts the DataTurks resume NER export to BIO-tagged `data/processed/ner/{train,val,test}.jsonl`, using the committed 80/10/10 split. |
| `eval_bi_encoder.py` | Sentence-BERT baseline: tunes the fit-label cut-offs on train, reports validation metrics and saves `results/bi_encoder.json`. Run `prepare_fit_data.py` first. |
| `eval_matching.py` | Skill and experience matching: for each fit label on train, how often the score is known and its average. Saves `results/matching.json`. Run `prepare_fit_data.py` first. |
| `train_cross_encoder.py` | Fine-tunes the ms-marco MiniLM cross-encoder (new 3-label head) on masked resumes, keeps the best epoch by validation macro-F1 in `models/cross_encoder/` (git-ignored) and saves `results/cross_encoder_training.json`. Run `prepare_fit_data.py` first. |
| `eval_cross_encoder.py` | Compares the trained cross-encoder (truncated and chunked) with the mpnet baseline on validation, with a bootstrap over job descriptions, and saves `results/cross_encoder.json`. Run after `train_cross_encoder.py` and `eval_bi_encoder.py`. |
| `learn_weights.py` | Scores every validation pair four ways (semantic, fit, skills, experience), learns the score weights with logistic regression in 5-fold cross-validation grouped by job description, and saves `results/scoring_weights.json` plus `data/processed/fit/validation_scores.parquet` (git-ignored). Run after `train_cross_encoder.py` and `train_bilstm_crf.py`. |
| `eval_ranking.py` | Ranking metrics on validation (P@5/10 and MRR strict and lenient, graded NDCG@5/10) for the learned and hand-set weights, each single score and random order, with a bootstrap over job descriptions. Saves `results/ranking.json`. Run after `learn_weights.py`. |
| `eval_final_test.py` | Final fit-label and ranking results on the test split. Run once, when every choice is made. Saves `results/final_test.json`. |
| `eval_fairness.py` | Fairness swap test: gives each validation resume two versions that differ only in name, gender or both, scores them with and without masking, and reports how much scores and ranks move. Saves `results/fairness.json`. Run after `learn_weights.py`. |
| `eval_name_masking.py` | Compares the LSTM and DistilBERT at finding the names and locations to hide (recall on validation), also with other lines above the name, and saves `results/name_masking.json`. Run after `train_ner.py` and `train_bilstm_crf.py`. |
| `train_bilstm_crf.py` | Trains the BiLSTM-CRF tagger from scratch, keeps the best epoch by validation entity micro-F1 in `models/bilstm_crf/` (git-ignored), scores it once on the 21 test resumes, compares it with DistilBERT and saves `results/bilstm_crf_ner.json`. Run `prepare_ner_data.py` first. |
| `train_ner.py` | Fine-tunes `distilbert-base-cased` for BIO NER on overlapping 512-token windows (128-token stride), keeps the best epoch by validation entity micro-F1 in `models/ner/` (git-ignored) and saves `results/ner_training.json`. Run `prepare_ner_data.py` first. |
| `eval_ner.py` | Evaluates rules-only, NER-only (from `models/ner/`) and the hybrid parser on the 21 held-out test resumes, with focused NER-field and rule-field summaries, and saves `results/ner_test.json`. Run after `train_ner.py`. |
| `train_hmm.py` | HMM baseline for NER: picks its settings on validation, scores the 21 test resumes, compares with DistilBERT and saves `results/hmm_ner.json`. Run `prepare_ner_data.py` first. |

The docstring at the top of each script explains its outputs.
