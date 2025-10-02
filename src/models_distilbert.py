from typing import List
import numpy as np, pandas as pd, torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

MODEL_NAME = "distilbert-base-uncased"

def _best_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

class TxtDS(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len, classes):
        self.texts, self.labels = texts, labels
        self.tokenizer, self.max_len = tokenizer, max_len
        self.classes = classes
        self.c2i = {c:i for i,c in enumerate(classes)}
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        t = self.texts[idx]
        y = self.c2i[self.labels[idx]]
        enc = self.tokenizer(
            t, truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(y, dtype=torch.long)
        return item

def train_eval(texts, labels, epochs= 1, batch_size= 16, max_len= 256, lr = 2e-5, device: str | None = None):
    device = device or _best_device()
    classes = sorted(pd.unique(labels).tolist())
    i2c = {i: c for i, c in enumerate(classes)}

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True) 
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes)
    ).to(device)

    ds = TxtDS(texts, labels, tok, max_len, classes)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    opt = AdamW(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        pbar = tqdm(dl, desc="finetune", leave=False)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            pbar.set_postfix(loss=float(loss.detach().cpu()))

    def _chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i+n]

    model.eval()
    preds, probs_all = [], []
    with torch.no_grad():
        for chunk in _chunks(texts, batch_size):
            enc = tok(
                chunk, truncation=True, padding=True,
                max_length=max_len, return_tensors="pt"
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            probs_all.append(probs.cpu().numpy())
            preds.extend(torch.argmax(probs, dim=-1).cpu().numpy().tolist())
    probs_all = np.vstack(probs_all)
    y_pred = [i2c[i] for i in preds]

    acc = accuracy_score(labels, y_pred)
    f1_macro = f1_score(labels, y_pred, average="macro")
    cm = confusion_matrix(labels, y_pred, labels=classes)
    report = classification_report(labels, y_pred, output_dict=True, zero_division=0)
    metrics = {"model": "distilbert", "accuracy": acc, "f1_macro": f1_macro}
    for c in classes:
        metrics[f"f1_{c}"] = report.get(c, {}).get("f1-score", 0.0)
    metrics_df = pd.DataFrame([metrics])

    def predict_fn(batch_texts):
        model.eval()
        out_idx = []
        with torch.no_grad():
            for chunk in _chunks(batch_texts, batch_size):
                enc = tok(
                    chunk, truncation=True, padding=True,
                    max_length=max_len, return_tensors="pt"
                ).to(device)
                logits = model(**enc).logits
                out_idx.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
        return [i2c[i] for i in out_idx]

    def predict_proba_fn(batch_texts):
        model.eval()
        allp = []
        with torch.no_grad():
            for chunk in _chunks(batch_texts, batch_size):
                enc = tok(
                    chunk, truncation=True, padding=True,
                    max_length=max_len, return_tensors="pt"
                ).to(device)
                logits = model(**enc).logits
                allp.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(allp)

    hf_bundle = {"model": model, "tokenizer": tok, "device": device, "max_len": max_len}
    return predict_fn, predict_proba_fn, hf_bundle, metrics_df, cm, classes
