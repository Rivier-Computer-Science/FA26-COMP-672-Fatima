"""Download the UCI SMS collection and create fixed, grouped data splits.
Run from the repository: python src/prepare_data.py
"""
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw" / "SMSSpamCollection"
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42
SIMILARITY = 0.85


def download():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            RAW.write_bytes(archive.read("SMSSpamCollection"))
    return RAW.read_bytes()


def normal_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template_key(text):
    text = normal_key(text)
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " emailtoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split()) or normal_key(text)


def load_clean(raw):
    rows = []
    invalid = 0
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        label, separator, text = line.partition("\t")
        if not separator or label not in {"ham", "spam"} or not text.strip():
            invalid += 1
            continue
        rows.append((f"sms_{number:05d}", label, text, normal_key(text)))
    df = pd.DataFrame(rows, columns=["example_id", "label", "text", "key"])
    conflicting = df.groupby("key")["label"].transform("nunique") > 1
    conflict_count = int(conflicting.sum())
    df = df.loc[~conflicting].copy()
    before = len(df)
    df = df.drop_duplicates("key").reset_index(drop=True)
    return df, {"raw_lines": len(raw.decode("utf-8-sig").splitlines()),
                "invalid_rows": invalid, "conflicting_label_rows_removed": conflict_count,
                "normalized_duplicate_rows_removed": before - len(df)}


def group_messages(df):
    # Group similar message templates, without learning a vocabulary from test data.
    keys = df["text"].map(template_key).tolist()
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for i, key in enumerate(keys):
        if key in seen:
            union(i, seen[key])
        else:
            seen[key] = i

    # Stateless hashed character n-grams, cosine similarity, fixed threshold.
    vec = HashingVectorizer(analyzer="char", ngram_range=(3, 5),
                            n_features=2**20, alternate_sign=False, norm="l2")
    features = vec.transform(keys)
    for start in range(0, len(keys), 128):
        block = (features[start:start + 128] @ features.T).tocoo()
        for row, col in zip(block.row[block.data >= SIMILARITY],
                            block.col[block.data >= SIMILARITY]):
            i, j = start + int(row), int(col)
            if i < j:
                union(i, j)
    return [df.iloc[find(i)]["example_id"] for i in range(len(keys))]


def split_data(df):
    # Twenty group-aware, approximately stratified folds: 14/3/3.
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    folds = np.full(len(df), -1, dtype=int)
    for fold, (_, indices) in enumerate(splitter.split(df, df["label"], df["group_id"])):
        folds[indices] = fold
    assert (folds >= 0).all()
    df["split"] = np.where(folds < 14, "train", np.where(folds < 17, "dev", "test"))
    assert df.groupby("group_id")["split"].nunique().max() == 1
    assert df["example_id"].is_unique
    assert df.groupby("split")["label"].nunique().eq(2).all()
    return df


def main():
    raw = download()
    df, stats = load_clean(raw)
    df["group_id"] = group_messages(df)
    df = split_data(df)
    DATA.mkdir(exist_ok=True)
    processed = DATA / "processed"
    processed.mkdir(exist_ok=True)
    fields = ["example_id", "label", "text", "group_id", "split"]
    # No raw text or test labels in the public split manifest.
    df[["example_id", "group_id", "split"]].to_csv(DATA / "split_ids.csv", index=False)
    for name in ("train", "dev", "test"):
        df.loc[df["split"] == name, fields].to_csv(processed / f"{name}.csv", index=False)
    counts = pd.crosstab(df["split"], df["label"]).reindex(["train", "dev", "test"])
    counts["total"] = counts.sum(axis=1)
    stats.update({"source_url": URL, "raw_sha256": hashlib.sha256(raw).hexdigest(),
                  "seed": SEED, "similarity_threshold": SIMILARITY,
                  "clean_rows": len(df), "groups": int(df["group_id"].nunique()),
                  "cross_split_groups": 0,
                  "split_counts": counts.astype(int).to_dict(orient="index")})
    (DATA / "data_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("Data preparation complete.")
    print(json.dumps(stats, indent=2))
    print("\nSplit summary:")
    print(counts.to_string())
    print("\nLeakage check passed: no identified message group crosses splits.")
    print("Saved data/split_ids.csv and data/data_summary.json")
    print("Local text files: data/processed/train.csv, dev.csv, test.csv")


if __name__ == "__main__":
    main()
