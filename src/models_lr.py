from typing import List
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

def make_pipeline():
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.98)
    return Pipeline([("tfidf", vec), ("clf", LogisticRegression(max_iter=500))])

def train_eval(X, y):
    pipe = make_pipeline()
    pipe.fit(X, y)

    clf = pipe.named_steps["clf"]
    classes = list(clf.classes_)

    y_pred = pipe.predict(X)
    acc = accuracy_score(y, y_pred)
    f1_macro = f1_score(y, y_pred, average="macro")
    cm = confusion_matrix(y, y_pred, labels=classes)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    metrics = {"model":"logreg","accuracy":acc,"f1_macro":f1_macro}
    for c in classes:
        metrics[f"f1_{c}"] = report.get(c,{}).get("f1-score",0.0)

    predict_fn = pipe.predict
    predict_proba_fn = pipe.predict_proba

    return (predict_fn, predict_proba_fn, pipe, 
            pd.DataFrame([metrics]), cm, classes)

def top_features(pipe, classes, top_k=20):
    clf = pipe.named_steps["clf"]
    vec = pipe.named_steps["tfidf"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame()
    feature_names = np.array(vec.get_feature_names_out())
    coef = clf.coef_
    rows = []


    if coef.ndim == 1 or coef.shape[0] == 1:
        w = coef.ravel()
        pos_class = clf.classes_[1]
        neg_class = clf.classes_[0]
        top_pos_idx = np.argsort(w)[-top_k:][::-1]
        top_neg_idx = np.argsort(w)[:top_k]
        for rank, i in enumerate(top_pos_idx, 1):
            rows.append({"class": pos_class, "weight_sign":"top+", "rank":rank,
                         "feature": feature_names[i], "weight": float(w[i])})
        for rank, i in enumerate(top_neg_idx, 1):
            rows.append({"class": neg_class, "weight_sign":"top-", "rank":rank,
                         "feature": feature_names[i], "weight": float(w[i])})
        return pd.DataFrame(rows)

    for idx, cls in enumerate(classes):
        w = coef[idx]
        top_pos_idx = np.argsort(w)[-top_k:][::-1]
        top_neg_idx = np.argsort(w)[:top_k]
        for rank, i in enumerate(top_pos_idx, 1):
            rows.append({"class":cls,"weight_sign":"top+","rank":rank,
                         "feature":feature_names[i],"weight":float(w[i])})
        for rank, i in enumerate(top_neg_idx, 1):
            rows.append({"class":cls,"weight_sign":"top-","rank":rank,
                         "feature":feature_names[i],"weight":float(w[i])})
    return pd.DataFrame(rows)