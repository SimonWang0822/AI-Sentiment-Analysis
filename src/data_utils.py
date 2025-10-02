import pandas as pd, json, re, html

_TAG_RE = re.compile(r"<[^>]+>")

def clean_text(t: str) -> str:
    if not isinstance(t, str):
        t = str(t)
    t = html.unescape(t)
    t = _TAG_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def load_imdb_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"review","sentiment"}.issubset(df.columns):
        raise ValueError("IMDB CSV must contain columns: review,sentiment")
    df = df.rename(columns={"review":"text","sentiment":"label"})
    df["label"] = df["label"].astype(str).str.lower().map({
        "positive":"positive","pos":"positive",
        "negative":"negative","neg":"negative"
    })
    df = df.dropna(subset=["label"])
    df["id"] = range(1, len(df)+1)
    df["text"] = df["text"].astype(str).map(clean_text)
    return df[["id","text","label"]]

def load_human_rationales_imdb(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "rationale_keywords" not in df.columns:
        df["rationale_keywords"] = ""
    if "id" in df.columns:
        df["id"] = df["id"].astype(int)
    if "text" in df.columns:
        df["text"] = df["text"].astype(str)
        df["text"] = df["text"].map(clean_text)
    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.lower().str.strip()
    return df

def attach_rationales_to_imdb(imdb_df: pd.DataFrame, human_rat_df: pd.DataFrame) -> pd.DataFrame:
    if "id" in human_rat_df.columns:
        merged = imdb_df.merge(human_rat_df[["id","rationale_keywords"]], on="id", how="left")
    elif "text" in human_rat_df.columns:
        merged = imdb_df.merge(human_rat_df[["text","rationale_keywords"]], on="text", how="left")
    else:
        imdb_df["rationale_keywords"] = ""
        merged = imdb_df
    merged["rationale_keywords"] = merged["rationale_keywords"].fillna("")
    return merged

def load_sarcasm(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("headline") or obj.get("text") or obj.get("title") or ""
            rows.append({"text": clean_text(txt)})
    return pd.DataFrame(rows)

def load_sarcasm(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("headline") or obj.get("title") or ""
            lbl = obj.get("label")
            is_sarc = obj.get("is_sarcastic")
            rows.append({"text": clean_text(txt), "label": lbl, "is_sarcastic": is_sarc})
    df = pd.DataFrame(rows)

    df["text"] = df["text"].astype(str).map(clean_text)

    if df["label"].notna().any():
        df["gold_label"] = df["label"].astype(str).str.lower().str.strip()
    else:
        def _proxy(x):
            if pd.isna(x):
                return None
            return "negative" if int(x) == 1 else "positive"
        df["gold_label"] = df["is_sarcastic"].map(_proxy)

    return df[["text", "gold_label"]]
