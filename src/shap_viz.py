import os, numpy as np
import shap
from pathlib import Path
from typing import List, Callable, Optional
import matplotlib.pyplot as plt

def shap_text_explanations(predict_proba_fn, class_names, texts, outdir, model_name, max_examples = 12):
    if not texts:
        return
    os.makedirs(outdir, exist_ok=True)
    td = os.path.join(outdir, f"shap_text_{model_name}")
    os.makedirs(td, exist_ok=True)

    masker = shap.maskers.Text()
    explainer = shap.Explainer(lambda x: predict_proba_fn(list(x)), masker, output_names=class_names)

    sample = texts[:max_examples]
    sh = explainer(sample)

    probs = predict_proba_fn(sample)
    preds = probs.argmax(axis=1)

    for i, (ex, cls_idx) in enumerate(zip(sh, preds), start=1):
        html_obj = shap.plots.text(ex[:, cls_idx], display=False)
        html_str = html_obj.data if hasattr(html_obj, "data") else str(html_obj)
        path = os.path.join(td, f"example_{i:02d}_pred-{class_names[cls_idx]}.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html_str)

    index_html = "<h2>SHAP Text Explanations</h2><ul>" + "".join(
        f'<li><a href="example_{i+1:02d}_pred-{class_names[preds[i]]}.html">'
        f'#{i+1:02d} → {class_names[preds[i]]}</a></li>'
        for i in range(len(sample))
    ) + "</ul>"
    Path(os.path.join(td, "index.html")).write_text(index_html, encoding="utf-8")

def shap_text_topk_bars(predict_proba_fn, class_names, texts, outdir, model_name, max_examples = 12, top_k = 15):
    if not texts: return
    os.makedirs(outdir, exist_ok=True)
    td = os.path.join(outdir, f"shap_text_{model_name}_bars")
    os.makedirs(td, exist_ok=True)

    masker = shap.maskers.Text()
    explainer = shap.Explainer(lambda x: predict_proba_fn(list(x)), masker, output_names=class_names)

    sample = texts[:max_examples]
    exp = explainer(sample)
    probs = predict_proba_fn(sample)
    preds = probs.argmax(axis=1)

    for i, cls_idx in enumerate(preds, start=1):
        e = exp[i-1][:, cls_idx]
        vals = e.values
        toks = e.data

        order = np.argsort(np.abs(vals))[-top_k:][::-1]
        vals_k = vals[order]
        toks_k = np.array(toks, dtype=object)[order]

        plt.figure(figsize=(10, 5))
        colors = ["#d62728" if v>0 else "#1f77b4" for v in vals_k]
        plt.barh(range(len(vals_k)), vals_k, color=colors)
        plt.yticks(range(len(vals_k)), toks_k)
        plt.gca().invert_yaxis()
        plt.title(f"Top-{top_k} token SHAP — pred={class_names[cls_idx]} (p={probs[i-1, cls_idx]:.3f})")
        plt.xlabel("SHAP value (impact on model output)")
        plt.tight_layout()
        plt.savefig(os.path.join(td, f"example_{i:02d}_pred-{class_names[cls_idx]}.png"), dpi=180)
        plt.close()


def shap_lr_global(pipe, texts_bg, texts_eval, outdir, top_k = 30):
    import shap, numpy as np
    import matplotlib.pyplot as plt
    from sklearn.pipeline import Pipeline

    assert isinstance(pipe, Pipeline), "Expected a sklearn Pipeline for LR."
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    X_bg   = vec.transform(texts_bg)
    X_eval = vec.transform(texts_eval)
    feature_names = vec.get_feature_names_out()

    explainer = None
    try:
        masker = shap.maskers.Independent(X_bg)
        explainer = shap.Explainer(clf, masker)
        use_new_api = True
    except Exception:
        try:
            explainer = shap.LinearExplainer(clf, X_bg, feature_perturbation="independent")
        except TypeError:
            explainer = shap.LinearExplainer(clf, X_bg)
        use_new_api = False

    if use_new_api:
        exp = explainer(X_eval)
        values = exp.values
        if values.ndim == 3:
            vals_abs = np.mean(np.abs(values), axis=2)
        else:
            vals_abs = np.abs(values)
        mean_abs = vals_abs.mean(axis=0)
        top_idx = np.argsort(mean_abs)[-top_k:]
        plt.figure(figsize=(9, 5))
        shap.plots.beeswarm(exp[:, top_idx], show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "shap_summary_lr.png"), dpi=160)
        plt.close()
    else:
        sv = explainer.shap_values(X_eval)
        if isinstance(sv, list):
            vals_abs = np.mean([np.abs(v) for v in sv], axis=0)
        else:
            vals_abs = np.abs(sv)
        mean_abs = vals_abs.mean(axis=0)
        top_idx = np.argsort(mean_abs)[-top_k:]
        plt.figure(figsize=(9, 5))
        shap.summary_plot(sv, X_eval[:, top_idx].toarray(),
                          feature_names=feature_names[top_idx], show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "shap_summary_lr.png"), dpi=160)
        plt.close()

    order = top_idx[np.argsort(mean_abs[top_idx])]
    plt.figure(figsize=(8, 6))
    plt.barh(feature_names[order], mean_abs[order])
    plt.title("LR: mean |SHAP| (top features)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "shap_bar_lr.png"), dpi=160)
    plt.close()
