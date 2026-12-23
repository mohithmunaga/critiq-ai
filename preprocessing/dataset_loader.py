"""IMDB Movie Reviews dataset loader, cleaner, splitter, and analytics generator."""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

from config import (
    DATASET_STATS_PATH,
    DATASETS_DIR,
    RANDOM_SEED,
    VAL_RATIO_FROM_TRAIN,
)
from preprocessing.clean_text import clean_base_text, clean_for_classical

TRAIN_CACHE_PATH = DATASETS_DIR / "imdb_train.csv"
TEST_CACHE_PATH = DATASETS_DIR / "imdb_test.csv"

LABEL_NAMES = {0: "Negative", 1: "Positive"}


def _download_imdb_splits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download the canonical 50,000 IMDB reviews dataset via HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("stanfordnlp/imdb")
    train_df = pd.DataFrame({"review": ds["train"]["text"], "label": ds["train"]["label"]})
    test_df = pd.DataFrame({"review": ds["test"]["text"], "label": ds["test"]["label"]})
    return train_df, test_df


def load_imdb_dataset(force_reload: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Load the IMDB train (25k) and test (25k) splits with preprocessing & leak-free checks.

    Returns:
        train_df: Training DataFrame (missing/empty rows removed, intra-train duplicates dropped).
        test_df: Held-out test DataFrame (missing/empty rows checked, kept canonical for fair comparison).
        audit: Dictionary summarizing raw counts, missing values, duplicates, and split sizes.
    """
    if not force_reload and TRAIN_CACHE_PATH.exists() and TEST_CACHE_PATH.exists():
        raw_train = pd.read_csv(TRAIN_CACHE_PATH)
        raw_test = pd.read_csv(TEST_CACHE_PATH)
    else:
        raw_train, raw_test = _download_imdb_splits()
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        raw_train.to_csv(TRAIN_CACHE_PATH, index=False)
        raw_test.to_csv(TEST_CACHE_PATH, index=False)

    raw_train_count = len(raw_train)
    raw_test_count = len(raw_test)

    # 1. Missing / empty review handling
    train_missing = int(raw_train["review"].isna().sum() + raw_train["label"].isna().sum())
    test_missing = int(raw_test["review"].isna().sum() + raw_test["label"].isna().sum())

    train_df = raw_train.dropna(subset=["review", "label"]).copy()
    test_df = raw_test.dropna(subset=["review", "label"]).copy()

    train_df["review"] = train_df["review"].astype(str)
    test_df["review"] = test_df["review"].astype(str)
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)

    train_df = train_df[train_df["review"].str.strip().str.len() > 0].reset_index(drop=True)
    test_df = test_df[test_df["review"].str.strip().str.len() > 0].reset_index(drop=True)

    # 2. Duplicate inspection & intra-train deduplication (prevent overfitting to duplicates)
    train_norm = train_df["review"].map(clean_base_text)
    test_norm = test_df["review"].map(clean_base_text)

    train_dup_count = int(train_norm.duplicated().sum())
    test_dup_count = int(test_norm.duplicated().sum())
    train_test_overlap = int(test_norm.isin(set(train_norm)).sum())

    train_df = train_df.loc[~train_norm.duplicated()].reset_index(drop=True)

    audit = {
        "raw_total_reviews": raw_train_count + raw_test_count,
        "raw_train_reviews": raw_train_count,
        "raw_test_reviews": raw_test_count,
        "missing_values_removed": train_missing + test_missing,
        "intra_train_duplicates_removed": train_dup_count,
        "intra_test_duplicates_detected": test_dup_count,
        "train_test_exact_overlap_detected": train_test_overlap,
        "final_train_reviews": len(train_df),
        "final_test_reviews": len(test_df),
    }
    return train_df, test_df, audit


def get_train_val_split(
    train_df: pd.DataFrame,
    val_ratio: float = VAL_RATIO_FROM_TRAIN,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic stratified train/validation split strictly from the train split."""
    tr_df, val_df = train_test_split(
        train_df,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_df["label"],
    )
    return tr_df.reset_index(drop=True), val_df.reset_index(drop=True)


def _top_words(texts: pd.Series, top_n: int = 25) -> list:
    """Compute top non-stopword unigrams with frequency counts."""
    counter: Counter = Counter()
    stop_words = ENGLISH_STOP_WORDS | {"br", "movie", "film", "one", "like", "just", "time", "really"}
    for text in texts:
        cleaned = clean_for_classical(text)
        tokens = [tok for tok in cleaned.split() if len(tok) > 2 and tok not in stop_words and not tok.isdigit()]
        counter.update(tokens)
    return [{"word": word, "count": int(count)} for word, count in counter.most_common(top_n)]


def compute_and_save_dataset_stats(force_recompute: bool = False) -> Dict:
    """Compute comprehensive dataset statistics from the actual IMDB dataset and cache to JSON."""
    if not force_recompute and DATASET_STATS_PATH.exists():
        return json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))

    train_df, test_df, audit = load_imdb_dataset()
    full_df = pd.concat(
        [
            train_df.assign(split="train"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )

    cleaned_reviews = full_df["review"].map(clean_base_text)
    word_counts = cleaned_reviews.str.split().str.len().to_numpy()
    char_counts = cleaned_reviews.str.len().to_numpy()

    pos_mask = full_df["label"] == 1
    neg_mask = full_df["label"] == 0

    # Length distribution histogram (word count bins)
    bins = [0, 50, 100, 150, 200, 300, 500, 1000, 10000]
    bin_labels = ["1-50", "51-100", "101-150", "151-200", "201-300", "301-500", "501-1000", "1000+"]
    hist_pos, _ = np.histogram(word_counts[pos_mask.to_numpy()], bins=bins)
    hist_neg, _ = np.histogram(word_counts[neg_mask.to_numpy()], bins=bins)

    stats = {
        "dataset_name": "IMDB Movie Reviews (aclImdb v1)",
        "audit": audit,
        "total_reviews_raw": audit["raw_total_reviews"],
        "total_reviews_processed": len(full_df),
        "train_reviews": len(train_df),
        "test_reviews": len(test_df),
        "positive_count": int(pos_mask.sum()),
        "negative_count": int(neg_mask.sum()),
        "train_positive_count": int((train_df["label"] == 1).sum()),
        "train_negative_count": int((train_df["label"] == 0).sum()),
        "test_positive_count": int((test_df["label"] == 1).sum()),
        "test_negative_count": int((test_df["label"] == 0).sum()),
        "length_stats": {
            "avg_words": round(float(np.mean(word_counts)), 2),
            "median_words": round(float(np.median(word_counts)), 2),
            "p90_words": round(float(np.percentile(word_counts, 90)), 2),
            "min_words": int(np.min(word_counts)),
            "max_words": int(np.max(word_counts)),
            "avg_chars": round(float(np.mean(char_counts)), 2),
            "avg_words_positive": round(float(np.mean(word_counts[pos_mask.to_numpy()])), 2),
            "avg_words_negative": round(float(np.mean(word_counts[neg_mask.to_numpy()])), 2),
        },
        "length_distribution": {
            "labels": bin_labels,
            "positive": [int(x) for x in hist_pos],
            "negative": [int(x) for x in hist_neg],
        },
        "top_words": {
            "overall": _top_words(full_df["review"], top_n=20),
            "positive": _top_words(full_df.loc[pos_mask, "review"], top_n=20),
            "negative": _top_words(full_df.loc[neg_mask, "review"], top_n=20),
        },
    }

    DATASET_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = compute_and_save_dataset_stats(force_recompute=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "top_words"}, indent=2))
