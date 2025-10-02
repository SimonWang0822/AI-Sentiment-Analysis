import re, html, numpy as np, torch
from pathlib import Path

def _display_tokens_with_spans(text):
    toks, spans = [], []
    for m in re.finditer(r"\w+|[^\w\s]", text, re.UNICODE):
        toks.append(m.group(0))
        spans.append((m.start(), m.end()))
    return toks, spans

def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p)

def mask_occlusion_scores(hf, text, classes, target_idx=None, max_len=None, clip_quantile=0.80):
    model = hf["model"]; tok = hf["tokenizer"]; device = hf["device"]
    max_len = max_len or hf.get("max_len", 256)
    model.eval()

    enc = tok(
        text,
        return_offsets_mapping=True,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    input_ids = enc["input_ids"].clone()
    attn = enc["attention_mask"].clone()

    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    tgt = int(np.argmax(probs)) if target_idx is None else target_idx
    base_logit = _logit(float(probs[tgt]))

    ids = input_ids[0]
    mask_id = tok.mask_token_id
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    keep_idx = [
        i for i, tid in enumerate(ids.tolist())
        if attn[0, i] == 1 and tid not in (cls_id, sep_id, pad_id)
    ]

    wp_scores = np.zeros(len(ids), dtype=float)
    for i in keep_idx:
        occl = input_ids.clone()
        occl[0, i] = mask_id
        with torch.no_grad():
            logits = model(input_ids=occl.to(device), attention_mask=attn.to(device)).logits
            p = torch.softmax(logits, dim=-1).cpu().numpy()[0, tgt]
        wp_scores[i] = base_logit - _logit(float(p))

    char_scores = np.zeros(len(text), dtype=float)
    for i in keep_idx:
        start, end = offsets[i]
        if start < end and end <= len(text):
            char_scores[start:end] += wp_scores[i]

    disp_toks, disp_spans = _display_tokens_with_spans(text)
    disp_scores = []
    for (s, e) in disp_spans:
        if e > s:
            seg = char_scores[s:e]
            score = float(seg.mean()) if seg.size else 0.0
        else:
            score = 0.0
        disp_scores.append(score)

    if len(disp_scores):
        q = np.quantile(disp_scores, clip_quantile)
        disp_scores = [v if v >= q else 0.0 for v in disp_scores]

    pred_class = classes[tgt]
    pred_prob = float(probs[tgt])
    return disp_toks, disp_scores, pred_prob, pred_class

def save_html_heatmap(tokens, scores, out_path, title="", human_kws=None):
    human_kws = {k.strip().lower() for k in (human_kws or []) if k.strip()}
    arr = np.array(scores, dtype=float)
    norm = np.zeros_like(arr) if arr.ptp() == 0 else (arr - arr.min()) / (arr.ptp())
    chips = []
    for t, n, s in zip(tokens, norm, scores):
        bg = int(255 - n * 155)
        style = f"background-color: rgb(255,{bg},{bg}); padding:2px 4px; border-radius:4px;"
        if t.lower() in human_kws:
            style += " border: 2px solid #2e7d32;"
        chips.append(f'<span style="{style}" title="score={s:.4f}">{html.escape(t)}</span>')
    html_doc = f"""<!doctype html><meta charset='utf-8'>
    <style>body{{font-family:system-ui;line-height:1.6;padding:24px}} .toks{{display:flex;flex-wrap:wrap;gap:6px}}</style>
    <h2>{html.escape(title)}</h2>
    <p>white = little effect, darker red = larger effect, green border = human rationale</p>
    <div class="toks">{' '.join(chips)}</div>"""
    Path(out_path).write_text(html_doc, encoding="utf-8")
