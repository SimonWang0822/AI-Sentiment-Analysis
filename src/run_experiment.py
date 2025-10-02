import argparse, os, pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from .data_utils import (
    load_imdb_csv, load_human_rationales_imdb, attach_rationales_to_imdb, load_sarcasm
)
from .eval_plot import plot_confusion_matrix, rationale_overlap
from .sarcasm import probe as sarcasm_probe
from .explain import occlusion_importance, save_html_heatmap as save_html_generic
from .explain_transformer import mask_occlusion_scores, save_html_heatmap as save_html_tf
from .shap_viz import shap_text_explanations, shap_text_topk_bars, shap_lr_global

def run(dataset, imdb_csv, human_csv, human_rationales_csv, sarcasm_file, model, top_k, outdir):
    os.makedirs(outdir, exist_ok=True)

    if dataset == "imdb":
        df = load_imdb_csv(imdb_csv)
        if human_rationales_csv:
            hr = load_human_rationales_imdb(human_rationales_csv)
            df = attach_rationales_to_imdb(df, hr)
        else:
            df["rationale_keywords"] = ""
    elif dataset == "human":
        from .data_utils import load_human_labels_csv
        df = load_human_labels_csv(human_csv)
    else:
        raise ValueError("dataset must be 'imdb' or 'human'")

    texts = df["text"].tolist()
    labels = df["label"].tolist()
    if "rationale_keywords" not in df.columns:
        df["rationale_keywords"] = ""
    human_df = df[["id", "text", "label", "rationale_keywords"]].copy()

    aux = None

    if model == "logreg":
        from .models_lr import train_eval, top_features
        predict_fn, predict_proba_fn, pipe, metrics_df, cm, classes = train_eval(texts, labels)
        aux = pipe
        tf = top_features(pipe, classes, top_k=top_k)
        if len(tf):
            tf.to_csv(f"{outdir}/top_features_{model}.csv", index=False)
            rationale_overlap(human_df, tf, model, top_k=top_k).to_csv(
                f"{outdir}/rationale_overlap_{model}.csv", index=False
            )

    elif model == "lstm":
        from .models_lstm import train_eval
        predict_fn, predict_proba_fn, _, metrics_df, cm, classes = train_eval(texts, labels)

    elif model == "distilbert":
        from .models_distilbert import train_eval
        predict_fn, predict_proba_fn, hf_bundle, metrics_df, cm, classes = train_eval(texts, labels)
        aux = hf_bundle

    else:
        raise ValueError("model must be one of: logreg, lstm, distilbert")

    metrics_df.to_csv(f"{outdir}/metrics_summary_{model}.csv", index=False)
    plot_confusion_matrix(cm, model, f"{outdir}/confusion_matrix_{model}.png", classes)
    shap_text_explanations(predict_proba_fn, classes, texts, outdir, model, max_examples=12)
    shap_text_topk_bars(predict_proba_fn, classes, texts, outdir, model, max_examples=12, top_k=15)
    if model == "logreg":
        bg = texts[:500]
        ev = texts[:1000]
        shap_lr_global(aux, bg, ev, outdir, top_k=30)

    exp_dir = os.path.join(outdir, "explanations_imdb")
    os.makedirs(exp_dir, exist_ok=True)

    use_tf_mask = (model == "distilbert")
    hf = aux if use_tf_mask else None

    for _, row in human_df.head(50).iterrows():
        text = row["text"]; rid = row["id"]
        human_kws = [t.strip() for t in str(row["rationale_keywords"]).split(",") if t.strip()]

        if use_tf_mask:
            toks, scores, base, tgt_class = mask_occlusion_scores(
                hf, text, classes, clip_quantile=0.80, max_len=hf.get("max_len", 256)
            )
            save_html_tf(
                toks, scores,
                out_path=os.path.join(exp_dir, f"id_{rid}_distilbert.html"),
                title=f"IMDB id={rid} | predicted={tgt_class} p={base:.3f} | model=distilbert",
                human_kws=human_kws
            )
        else:
            toks, scores, tgt_class, base = occlusion_importance(
                predict_proba_fn, text, classes, window=1, clip_quantile=0.80
            )
            save_html_generic(
                toks, scores,
                out_path=os.path.join(exp_dir, f"id_{rid}_{model}.html"),
                title=f"IMDB id={rid} | predicted={tgt_class} p={base:.3f} | model={model}",
                human_kws=human_kws
            )

    if sarcasm_file:
        s_df = load_sarcasm(sarcasm_file)
        shap_text_explanations(
            predict_proba_fn=predict_proba_fn,
            class_names=classes,
            texts=s_df["text"].tolist(),
            outdir=os.path.join(outdir, "shap_sarcasm"),
            model_name=model,
            max_examples=12
        )

        preds = predict_fn(s_df["text"].tolist())
        out = pd.DataFrame({"text": s_df["text"], "gold": s_df.get("gold_label"), "pred": preds})
        out.to_csv(f"{outdir}/sarcasm_predictions_{model}.csv", index=False)

        mask = out["gold"].notna() if "gold" in out.columns else pd.Series([False]*len(out))
        if mask.any():
            acc = accuracy_score(out.loc[mask, "gold"], out.loc[mask, "pred"])
            f1m = f1_score(out.loc[mask, "gold"], out.loc[mask, "pred"], average="macro", zero_division=0)
            pd.DataFrame([{"model": model, "sarcasm_accuracy": acc, "sarcasm_f1_macro": f1m}])\
              .to_csv(f"{outdir}/sarcasm_metrics_{model}.csv", index=False)

        exp_s_dir = os.path.join(outdir, "explanations_sarcasm")
        os.makedirs(exp_s_dir, exist_ok=True)
        for i, r in out.head(50).iterrows():
            text = r["text"]
            if use_tf_mask:
                toks, scores, base, tgt_class = mask_occlusion_scores(hf, text, classes, clip_quantile=0.80)
                save_html_tf(
                    toks, scores,
                    out_path=os.path.join(exp_s_dir, f"sarc{i+1}_distilbert.html"),
                    title=f"Sarcasm {i+1} | predicted={tgt_class} p={base:.3f} | model=distilbert"
                )
            else:
                toks, scores, tgt_class, base = occlusion_importance(
                    predict_proba_fn, text, classes, window=1, clip_quantile=0.80
                )
                save_html_generic(
                    toks, scores,
                    out_path=os.path.join(exp_s_dir, f"sarc{i+1}_{model}.html"),
                    title=f"Sarcasm {i+1} | predicted={tgt_class} p={base:.3f} | model={model}"
                )

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["imdb","human"], required=True)
    ap.add_argument("--imdb_csv", default=None)
    ap.add_argument("--human_csv", default=None)
    ap.add_argument("--human_rationales_csv", default=None)
    ap.add_argument("--sarcasm_file", default=None)
    ap.add_argument("--model", choices=["logreg","lstm","distilbert"], required=True)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()
    run(args.dataset, args.imdb_csv, args.human_csv, args.human_rationales_csv,
        args.sarcasm_file, args.model, args.top_k, args.outdir)
