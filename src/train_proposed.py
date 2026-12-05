"""Train the word + character TF-IDF classifier using train/dev only.
Run from the repository: python src/train_proposed.py
"""
import json
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from train_baseline import (RESULTS, SEED, WORD_SETTINGS, CLASSIFIER_SETTINGS,
                            read_split, make_word_features, make_classifier, evaluate)

# Keep the word branch and logistic regression identical to the baseline.
# Character n-grams are contiguous sequences of 3 to 5 characters.
CHAR_SETTINGS = dict(lowercase=True, analyzer="char", ngram_range=(3, 5),
                     min_df=2, sublinear_tf=True, norm="l2", use_idf=True,
                     smooth_idf=True)


def make_proposed():
    features = FeatureUnion([
        ("word", make_word_features()),
        ("char", TfidfVectorizer(**CHAR_SETTINGS)),
    ])
    return Pipeline([("features", features), ("classifier", make_classifier())])


def main():
    train, dev = read_split("train"), read_split("dev")
    for column in ("example_id", "group_id"):
        if set(train[column]) & set(dev[column]):
            raise ValueError(f"Training/development leakage: {column}")

    baseline = json.loads((RESULTS / "baseline_dev_metrics.json").read_text(encoding="utf-8"))
    baseline_config = json.loads((RESULTS / "baseline_config.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(RESULTS / "baseline_dev_predictions.csv", dtype=str,
                           keep_default_na=False)
    expected = dev[["example_id", "group_id", "label"]].rename(columns={"label": "true_label"})
    cols = ["example_id", "group_id", "true_label"]
    if not previous[cols].sort_values("example_id").reset_index(drop=True).equals(
            expected[cols].sort_values("example_id").reset_index(drop=True)):
        raise ValueError("Baseline predictions do not match the current development split")
    if (baseline_config["word_tfidf"] != json.loads(json.dumps(WORD_SETTINGS))
            or baseline_config["logistic_regression"] != CLASSIFIER_SETTINGS
            or baseline_config["training_rows"] != len(train)
            or baseline_config["development_rows"] != len(dev)
            or baseline_config["test_data_used"] is not False):
        raise ValueError("Baseline configuration does not match this comparison")

    model = make_proposed()
    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    fit_seconds = time.perf_counter() - start
    branches = dict(model.named_steps["features"].transformer_list)
    word_count = len(branches["word"].vocabulary_)
    char_count = len(branches["char"].vocabulary_)
    if word_count != baseline_config["word_feature_count"]:
        raise ValueError("Word feature count differs from baseline")
    metrics = evaluate(model, dev, "proposed", "dev", fit_seconds)
    config = dict(seed=SEED, word_tfidf=WORD_SETTINGS, char_tfidf=CHAR_SETTINGS,
                  logistic_regression=CLASSIFIER_SETTINGS, feature_weights={"word": 1, "char": 1},
                  feature_normalization="Each branch L2 normalized separately; no additional joint normalization",
                  primary_metric="macro_f1", minimum_meaningful_gain=0.02,
                  training_rows=len(train), development_rows=len(dev),
                  word_feature_count=word_count, char_feature_count=char_count,
                  total_feature_count=word_count + char_count, test_data_used=False)
    (RESULTS / "proposed_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    keys = ("accuracy", "macro_f1", "spam_precision", "spam_recall", "spam_f1",
            "ham_f1", "fit_seconds", "predict_seconds")
    comparison = pd.DataFrame([{"metric": k, "baseline": baseline[k],
                                "proposed": metrics[k], "difference": metrics[k] - baseline[k]}
                               for k in keys])
    comparison.to_csv(RESULTS / "development_comparison.csv", index=False)
    print("Proposed model: training and development evaluation complete.")
    print(f"Training messages: {len(train)} | Development messages: {len(dev)}")
    print(f"Word features: {word_count} | Character features: {char_count}")
    print(f"Total proposed features: {word_count + char_count}")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("Proposed confusion matrix (rows=true, columns=predicted; ham, spam):")
    print(metrics["confusion_matrix"])
    print("Saved development comparison, metrics, configuration, predictions and figure.")
    print("Final test data was not read or evaluated.")


if __name__ == "__main__":
    main()
