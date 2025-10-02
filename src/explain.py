import re, html, numpy as np, pandas as pd
from pathlib import Path

def _simple_tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)

def _logit(p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return np.log(p)

def occlusion_importance(predict_proba_fn, text, classes, target_class=None, window=1, clip_quantile=0.80):
    toks = _simple_tokenize(text)
    if not toks: return [], [], None, 0.0
    base_probs = predict_proba_fn([text])[0]
    tgt = int(np.argmax(base_probs)) if target_class is None else list(classes).index(target_class)
    base_score = _logit(float(base_probs[tgt]))

    scores = []
    n = len(toks)
    for i in range(n):
        j = min(i+window, n)
        reduced = " ".join(toks[:i] + toks[j:])
        probs = predict_proba_fn([reduced])[0]
        score = _logit(float(probs[tgt]))
        scores.append(base_score - score)

    q = np.quantile(scores, clip_quantile) if scores else 0.0
    scores = [s if s >= q else 0.0 for s in scores]
    return toks, scores, classes[tgt], float(base_probs[tgt])

def save_html_heatmap(tokens, scores, out_path, title="", human_kws=None):
    human_kws = {k.strip().lower() for k in (human_kws or []) if k.strip()}
    arr = np.array(scores, dtype=float)
    if arr.ptp() == 0: norm = np.zeros_like(arr)
    else: norm = (arr - arr.min()) / (arr.ptp())
    spans = []
    for tok, n, s in zip(tokens, norm, scores):
        bg = int(255 - n*155)
        style = f"background-color: rgb(255,{bg},{bg}); padding:2px 4px; border-radius:4px;"
        if tok.lower() in human_kws:
            style += " border: 2px solid #2e7d32;"
        spans.append(f'<span style="{style}" title="Δlogit={s:.4f}">{html.escape(tok)}</span>')
    html_doc = f"""<!doctype html><meta charset="utf-8">
    <style>body{{font-family:system-ui;line-height:1.6;padding:24px}} .toks{{display:flex;flex-wrap:wrap;gap:6px;}}</style>
    <h2>{html.escape(title)}</h2>
    <p>white = little effect, darker red = larger effect, green border = human rationale</p>
    <div class="toks">{' '.join(spans)}</div>"""
    Path(out_path).write_text(html_doc, encoding="utf-8")
