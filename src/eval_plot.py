import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def plot_confusion_matrix(cm, model_name, out_path, class_names):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(4,4))
    disp.plot(ax=ax, cmap=None, colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout(); fig.savefig(out_path, dpi=160); plt.close(fig)

def plot_model_scores(metrics_df, out_path):
    fig, ax = plt.subplots(figsize=(5,3))
    ax.bar(metrics_df["model"], metrics_df["f1_macro"])
    ax.set_ylabel("Macro F1"); ax.set_title("Macro F1 by Model")
    fig.tight_layout(); fig.savefig(out_path, dpi=160); plt.close(fig)

def rationale_overlap(human_df, top_features_df, model_name, top_k=20):
    rows = []
    for _, r in human_df.iterrows():
        label = r.get("label","")
        human_kws = [t.strip().lower() for t in str(r.get("rationale_keywords","")).split(",") if t.strip()]
        if len(top_features_df)==0:
            model_feats = set()
        else:
            subset = top_features_df[top_features_df["weight_sign"]=="top+"]
            if label in set(subset["class"].unique()):
                subset = subset[subset["class"]==label]
            model_feats = set(subset.sort_values("rank").head(top_k)["feature"].str.lower().tolist())
        overlap = set(human_kws) & model_feats if human_kws else set()
        jaccard = (len(overlap) / len(set(human_kws)|model_feats)) if (human_kws or model_feats) else 0.0
        rows.append({"id": r.get("id",""), "model": model_name, "label": label, "human_kws": ",".join(human_kws), "overlap": ",".join(sorted(overlap)), "jaccard": jaccard})
    return pd.DataFrame(rows)
