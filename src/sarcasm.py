import pandas as pd
POS_LEX = ["great","brilliant","fantastic","wonderful","excellent","love","amazing","success","smooth"]
def probe(sarcasm_df, predict_fn):
    rows = []
    preds = predict_fn(sarcasm_df["text"].tolist())
    for i, (t, y) in enumerate(zip(sarcasm_df["text"], preds), start=1):
        looks_positive = any(k in t.lower() for k in POS_LEX)
        rows.append({"id": i, "text": t, "pred_label": y, "has_positive_lexicon": looks_positive})
    return pd.DataFrame(rows)
