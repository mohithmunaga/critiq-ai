"""Train Model 1: Classical Machine Learning (TF-IDF + Logistic Regression)."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from config import LR_CONFIG, LR_MODEL_DIR, RANDOM_SEED
from preprocessing.clean_text import batch_clean
from preprocessing.dataset_loader import get_train_val_split, load_imdb_dataset


def _dir_size_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def train_classical_model(
    max_features: int = LR_CONFIG["max_features"],
    ngram_max: int = LR_CONFIG["ngram_range"][1],
    c_reg: float = LR_CONFIG["C"],
    max_iter: int = LR_CONFIG["max_iter"],
) -> dict:
    """Fit TF-IDF vectorizer and Logistic Regression on IMDB train split and save artifacts."""
    np.random.seed(RANDOM_SEED)

    train_df, _, audit = load_imdb_dataset()
    tr_df, val_df = get_train_val_split(train_df)

    start_time = time.perf_counter()

    # Fit strictly on full training data (after validating hyperparameters on val split)
    x_tr_clean = batch_clean(tr_df["review"], mode="classical")
    x_val_clean = batch_clean(val_df["review"], mode="classical")
    y_tr = tr_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    val_vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, ngram_max),
        sublinear_tf=LR_CONFIG["sublinear_tf"],
        min_df=2,
    )
    x_tr_vec = val_vectorizer.fit_transform(x_tr_clean)
    x_val_vec = val_vectorizer.transform(x_val_clean)

    val_clf = LogisticRegression(
        C=c_reg,
        max_iter=max_iter,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    val_clf.fit(x_tr_vec, y_tr)
    val_preds = val_clf.predict(x_val_vec)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_f1 = float(f1_score(y_val, val_preds))

    # Refit final artifact on complete training split (no test data touched)
    fit_start = time.perf_counter()
    x_full_train = batch_clean(train_df["review"], mode="classical")
    y_full_train = train_df["label"].to_numpy()

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, ngram_max),
        sublinear_tf=LR_CONFIG["sublinear_tf"],
        min_df=2,
    )
    x_train_tfidf = vectorizer.fit_transform(x_full_train)

    model = LogisticRegression(
        C=c_reg,
        max_iter=max_iter,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    model.fit(x_train_tfidf, y_full_train)
    training_duration_sec = round(time.perf_counter() - fit_start, 3)
    total_pipeline_sec = round(time.perf_counter() - start_time, 3)

    LR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = LR_MODEL_DIR / "model.joblib"
    vec_path = LR_MODEL_DIR / "vectorizer.joblib"
    joblib.dump(model, model_path, compress=3)
    joblib.dump(vectorizer, vec_path, compress=3)

    metadata = {
        "model_key": "logistic_regression",
        "display_name": "Logistic Regression (TF-IDF)",
        "framework": "scikit-learn",
        "training_duration_sec": training_duration_sec,
        "total_script_sec": total_pipeline_sec,
        "train_samples": int(len(train_df)),
        "val_accuracy": round(val_acc, 4),
        "val_f1": round(val_f1, 4),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "model_size_bytes": _dir_size_bytes(LR_MODEL_DIR),
        "config": {
            "max_features": max_features,
            "ngram_range": [1, ngram_max],
            "C": c_reg,
            "max_iter": max_iter,
            "sublinear_tf": LR_CONFIG["sublinear_tf"],
        },
        "dataset_audit": audit,
    }
    (LR_MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Logistic Regression] Trained in {training_duration_sec}s | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression sentiment classifier.")
    parser.add_argument("--max-features", type=int, default=LR_CONFIG["max_features"])
    parser.add_argument("--ngram-max", type=int, default=LR_CONFIG["ngram_range"][1])
    parser.add_argument("--C", type=float, default=LR_CONFIG["C"])
    parser.add_argument("--max-iter", type=int, default=LR_CONFIG["max_iter"])
    args = parser.parse_args()
    train_classical_model(
        max_features=args.max_features,
        ngram_max=args.ngram_max,
        c_reg=args.C,
        max_iter=args.max_iter,
    )
