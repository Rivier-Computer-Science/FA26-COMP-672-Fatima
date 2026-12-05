"""Train the word TF-IDF baseline and evaluate on development data only.
Run from the repository: python src/train_baseline.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LABELS = ["ham", "spam"]
SEED = 42
WORD_SETTINGS = dict(lowercase=True, analyzer="word", ngram_range=(1, 2),
                     token_pattern=r"(?u)\b\w+\b", min_df=2, sublinear_tf=True,
                     norm="l2", use_idf=True, smooth_idf=True)
CLASSIFIER_SETTINGS = dict(C=1.0, solver="lbfgs", max_iter=1000,
                           random_state=SEED)


def read_split(name):
    df = pd.read_csv(DATA / f"{name}.csv", keep_default_na=False, dtype=str)
    required = {"example_id", "group_id", "text", "label", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns in {name}")
    if (not df["example_id"].is_unique or not df["split"].eq(name).all()
            or set(df["label"]) != set(LABELS) or df["text"].str.strip().eq("").any()):
        raise ValueError(f"Invalid records in {name}")
    return df


def make_word_features():
    return TfidfVectorizer(**WORD_SETTINGS)


def make_classifier():
    return LogisticRegression(**CLASSIFIER_SETTINGS)


def make_baseline():
    return Pipeline([("features", make_word_features()), ("classifier", make_classifier())])


def evaluate(model, df, name, split, fit_seconds):
    start = time.perf_counter()
    predictions = model.predict(df["text"])
    predict_seconds = time.perf_counter() - start
    spam_index = list(model.classes_).index("spam")
    probabilities = model.predict_proba(df["text"])[:, spam_index]
    report = classification_report(df["label"], predictions, labels=LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(df["label"], predictions, labels=LABELS)
    metrics = {"model": name, "split": split, "n_examples": len(df),
               "accuracy": float(accuracy_score(df["label"], predictions)),
               "macro_f1": float(f1_score(df["label"], predictions, labels=LABELS,
                                          average="macro", zero_division=0)),
               "spam_precision": report["spam"]["precision"],
               "spam_recall": report["spam"]["recall"],
               "spam_f1": report["spam"]["f1-score"],
               "ham_f1": report["ham"]["f1-score"],
               "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
               "confusion_labels": LABELS, "confusion_matrix": matrix.tolist(),
               "classification_report": report}
    RESULTS.mkdir(exist_ok=True)
    stem = f"{name}_{split}"
    (RESULTS / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    # IDs, labels, and model outputs only; never publish the SMS text.
    saved = df[["example_id", "group_id", "label"]].rename(columns={"label": "true_label"}).copy()
    saved["predicted_label"] = predictions
    saved["spam_probability"] = probabilities
    saved.to_csv(RESULTS / f"{stem}_predictions.csv", index=False)
    figures = RESULTS / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name.replace('_', ' ').title()} - {split} set")
    fig.tight_layout()
    fig.savefig(figures / f"{stem}_confusion.png", dpi=180)
    plt.close(fig)
    return metrics


def main():
    train, dev = read_split("train"), read_split("dev")
    if set(train["group_id"]) & set(dev["group_id"]):
        raise ValueError("Training/development group leakage")
    if set(train["example_id"]) & set(dev["example_id"]):
        raise ValueError("Training/development ID leakage")
    model = make_baseline()
    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    elapsed = time.perf_counter() - start
    metrics = evaluate(model, dev, "baseline", "dev", elapsed)
    config = {"seed": SEED, "word_tfidf": WORD_SETTINGS,
              "logistic_regression": CLASSIFIER_SETTINGS,
              "primary_metric": "macro_f1", "minimum_meaningful_gain": 0.02,
              "training_rows": len(train), "development_rows": len(dev),
              "word_feature_count": len(model.named_steps["features"].vocabulary_),
              "test_data_used": False}
    (RESULTS / "baseline_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    print("Baseline training and development evaluation complete.")
    print(f"Training messages: {len(train)} | Development messages: {len(dev)}")
    print(f"Word features: {config['word_feature_count']}")
    for key in ("accuracy", "macro_f1", "spam_precision", "spam_recall", "spam_f1", "ham_f1", "fit_seconds", "predict_seconds"):
        print(f"{key}: {metrics[key]:.6f}")
    print("Confusion matrix (rows=true, columns=predicted; ham, spam):")
    print(metrics["confusion_matrix"])
    print("Saved development metrics, predictions, configuration and confusion figure.")
    print("Final test data was not read or evaluated.")


if __name__ == "__main__":
    main()
