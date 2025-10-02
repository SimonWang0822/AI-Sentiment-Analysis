from typing import List
import numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.callbacks import EarlyStopping


def build_lstm_model(vocab_size, num_classes, embed_dim=128, lstm_units=128, dropout=0.3):
    m = Sequential([
        Embedding(vocab_size, embed_dim, mask_zero=True),
        Bidirectional(LSTM(lstm_units, recurrent_dropout=0.0)),
        Dropout(dropout),
        Dense(num_classes, activation="softmax")
    ])
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return m

MAX_LEN = 300
NUM_WORDS = 50000
EPOCHS = 4
BATCH = 128 

def train_eval(texts, labels, max_len=256, num_words=30000, epochs=4, batch_size=64):
    classes = sorted(pd.unique(labels).tolist())
    c2i = {c:i for i,c in enumerate(classes)}
    y_int = np.array([c2i[c] for c in labels])
    y_1h = to_categorical(y_int, num_classes=len(classes))

    tok = Tokenizer(num_words=NUM_WORDS, oov_token="<unk>")
    tok.fit_on_texts(texts)
    X = pad_sequences(tok.texts_to_sequences(texts),
                    maxlen=MAX_LEN, padding="post", truncating="post")

    model = build_lstm_model(vocab_size=min(NUM_WORDS, len(tok.word_index)+1),
                            num_classes=len(classes))
    es = EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)
    model.fit(X, y_1h, epochs=EPOCHS, batch_size=BATCH, validation_split=0.1, callbacks=[es], verbose=1)

    probs = model.predict(X, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_lbl = [classes[i] for i in y_pred]

    acc = accuracy_score(labels, y_lbl)
    f1_macro = f1_score(labels, y_lbl, average="macro")
    cm = confusion_matrix(labels, y_lbl, labels=classes)
    report = classification_report(labels, y_lbl, output_dict=True, zero_division=0)
    metrics = {"model":"lstm","accuracy":acc,"f1_macro":f1_macro}
    for c in classes:
        metrics[f"f1_{c}"] = report.get(c,{}).get("f1-score",0.0)

    def _prep(batch_texts):
        return pad_sequences(tok.texts_to_sequences(batch_texts),
                             maxlen=max_len, padding="post", truncating="post")

    def predict_fn(batch_texts):
        p = model.predict(_prep(batch_texts), verbose=0)
        return [classes[i] for i in p.argmax(axis=1)]

    def predict_proba_fn(batch_texts):
        return model.predict(_prep(batch_texts), verbose=0)

    return (predict_fn, predict_proba_fn, None,
            pd.DataFrame([metrics]), cm, classes)
