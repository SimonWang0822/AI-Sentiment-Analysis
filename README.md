# Sentiment Analysis (IMDB) — Logistic Regression, LSTM, DistilBERT

This repo trains three sentiment models on the Kaggle IMDB 50K dataset, lets you attach your human rationale keywords to IMDB rows, compares them to what models actually rely on, and stress-tests all models on a news sarcasm dataset. It also generates token-level HTML heatmaps that show which words pushed each prediction.

## Features

### Models

Logistic Regression (TF-IDF) — fast, simple, interpretable weights
LSTM / BiLSTM (Keras) — sequence model with right-padding and masking
DistilBERT (HF Transformers) — strong contextual baseline (PyTorch)

All models reach ~0.95 accuracy on IMDB and drop to ~0.55 on sarcasm.

### Human vs Machine

Attach rationale words per IMDB row via id, rationale_keywords.
For LR: export top n-gram weights and rationale overlap (Jaccard).
For all models: token-level occlusion heatmaps (what tokens pushed the predictions) and SHAP text explanations(+global SHAP for LR).

### Outputs

Metrics (accuracy, macro-F1), confusion matrices
LR top features, human–model overlap tables
Sarcasm predictions + metrics
HTML heatmaps for IMDB and sarcasm examples

## Data

### IMDB

```csv
review,sentiment
"One of the other reviewers has mentioned ...",positive
...
```

### Human rationales (IMDB)

```csv
id,rationale_keywords
1,"hooked"
2,"wonderful,well chosen,masterful,well done"
```

### Sarcasm

```jsonl
{"is_sarcastic": 1, "headline": "thirtysomething scientists unveil doomsday clock of hair loss", "article_link": "https://www.theonion.com/thirtysomething-scientists-unveil-doomsday-clock-of-hai-1819586205"}
```

1 for negative, 0 for positive

## Run

Download requirments

```bash
pip install -r requirements.txt
```

Run

```bash
# Logistic Regression
python -m src.run_experiment \
  --dataset imdb \
  --imdb_csv data/IMDB Dataset.csv \
  --human_rationales_csv data/data/human_rationales_imdb.csv \
  --sarcasm_file data/Sarcasm_Headlines_Dataset_v2.json \
  --model logreg \
  --top_k 30 \
  --outdir outputs/imdb_logreg

# LSTM / BiLSTM
python -m src.run_experiment \
  --dataset imdb \
  --imdb_csv data/IMDB Dataset.csv \
  --human_rationales_csv data/human_rationales_imdb.csv \
  --sarcasm_file data/Sarcasm_Headlines_Dataset_v2.json \
  --model lstm \
  --outdir outputs/imdb_lstm

# DistilBERT
python -m src.run_experiment \
  --dataset imdb \
  --imdb_csv data/IMDB Dataset.csv \
  --human_rationales_csv data/human_rationales_imdb.csv \
  --sarcasm_file data/Sarcasm_Headlines_Dataset_v2.json \
  --model distilbert \
  --outdir outputs/imdb_distilbert
```


## Results Examples

### LSTM

![Alt text](outputs/imgs/LSTM.png)

### DistilBert

![Alt text](outputs/imgs/distilbert.png)

### Logreg

![Alt text](outputs/imgs/logreg.png)


