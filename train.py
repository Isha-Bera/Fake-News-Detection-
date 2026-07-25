"""
train.py
--------
Trains and compares multiple classifiers for fake news detection on
data/news.csv, picks the best one, and saves it (+ the TF-IDF vectorizer
+ metrics) into model/ for the Streamlit app to load.

Run:
    python data/create_dataset.py     # step 1: build/generate dataset
    python train.py                   # step 2: train + evaluate + save
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from utils import clean_text

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "data", "news.csv")
MODEL_DIR = os.path.join(HERE, "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(
            f"{DATA_CSV} not found. Run `python data/create_dataset.py` first."
        )
    df = pd.read_csv(DATA_CSV)
    df["title"] = df.get("title", "").fillna("")
    df["text"] = df["text"].fillna("")
    df["content"] = (df["title"] + " " + df["text"]).str.strip()
    df["clean_content"] = df["content"].apply(clean_text)
    df = df[df["clean_content"].str.len() > 0].reset_index(drop=True)
    return df


def main():
    print("Loading data...")
    df = load_data()
    print(f"Total rows: {len(df)}  |  label distribution:\n{df['label'].value_counts()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_content"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        max_df=0.85, min_df=2, ngram_range=(1, 2), max_features=20000
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.0),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(max_iter=5000),
    }

    results = {}
    best_name, best_model, best_f1 = None, None, -1

    print("\nTraining & evaluating candidate models...\n" + "-" * 60)
    for name, model in candidates.items():
        start = time.time()
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        elapsed = time.time() - start

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        cm = confusion_matrix(y_test, preds).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "train_time_sec": round(elapsed, 3),
            "confusion_matrix": cm,
        }

        print(f"{name:<28} acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}  ({elapsed:.2f}s)")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model

    print("-" * 60)
    print(f"\nBest model: {best_name}  (F1 = {best_f1:.4f})\n")
    print("Classification report for best model:")
    print(classification_report(y_test, best_model.predict(X_test_vec), target_names=["REAL", "FAKE"]))

    # Save artifacts
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({
            "best_model": best_name,
            "results": results,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }, f, indent=2)

    print(f"\nSaved model.pkl, vectorizer.pkl, metrics.json -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
