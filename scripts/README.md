# Scripts

Command-line scripts for downloading data, training and evaluating
models. Run each script from the repository root, for example:

```
python scripts/prepare_fit_data.py
```

Scripts take no command-line options: their settings are constants at the
top of each file, and the docstring at the top explains what the script does.

| Script | What it does |
|---|---|
| `prepare_fit_data.py` | Downloads the fit dataset, loads the saved validation split and writes `data/processed/fit/*.parquet`. |
| `eval_bi_encoder.py` | Sentence-BERT baseline: tunes the fit-label cut-offs on train, reports validation metrics and saves `results/bi_encoder.json`. Run `prepare_fit_data.py` first. |
