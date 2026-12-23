"""Unified evaluation pipeline across Logistic Regression, LSTM, and DistilBERT on IMDB test set."""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    CHARTS_DIR,
    CONFUSION_MATRICES_DIR,
    DISTILBERT_CONFIG,
    DISTILBERT_MODEL_DIR,
    EXPLAINABILITY_PATH,
    LR_MODEL_DIR,
    LSTM_MODEL_DIR,
    METRICS_PATH,
)
from preprocessing.clean_text import batch_clean, clean_for_classical, clean_for_lstm, clean_for_transformer
from preprocessing.dataset_loader import compute_and_save_dataset_stats, load_imdb_dataset


def _dir_size_mb(directory: Path) -> float:
    total = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "test_samples": int(len(y_true)),
    }


def _save_confusion_matrix_plot(cm: List[List[int]], title: str, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    fig.patch.set_facecolor("#0f1219")
    ax.set_facecolor("#0f1219")

    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=False,
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", color="#f3f4f6", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10, color="#9ca3af")
    ax.set_ylabel("True Label", fontsize=10, color="#9ca3af")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _generate_explainability_summary(model, vectorizer, top_k: int = 25) -> Dict:
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    top_pos_idx = np.argsort(coefs)[-top_k:][::-1]
    top_neg_idx = np.argsort(coefs)[:top_k]

    summary = {
        "model": "logistic_regression",
        "vocabulary_size": int(len(feature_names)),
        "intercept": round(float(model.intercept_[0]), 5),
        "top_positive_features": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 5)}
            for i in top_pos_idx
        ],
        "top_negative_features": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 5)}
            for i in top_neg_idx
        ],
    }
    EXPLAINABILITY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_logistic_regression(raw_reviews: List[str], y_true: np.ndarray) -> Dict:
    model_path = LR_MODEL_DIR / "model.joblib"
    vec_path = LR_MODEL_DIR / "vectorizer.joblib"
    meta_path = LR_MODEL_DIR / "metadata.json"

    if not model_path.exists() or not vec_path.exists():
        return {"available": False, "model_key": "logistic_regression"}

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    _generate_explainability_summary(model, vectorizer)

    cleaned = batch_clean(raw_reviews, mode="classical")
    t_batch0 = time.perf_counter()
    x_vec = vectorizer.transform(cleaned)
    y_prob = model.predict_proba(x_vec)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    batch_eval_sec = round(time.perf_counter() - t_batch0, 3)

    # Single-sample latency benchmark (100 held-out samples after 5 warmup calls)
    sample_texts = raw_reviews[:105]
    for s in sample_texts[:5]:
        _ = model.predict_proba(vectorizer.transform([clean_for_classical(s)]))
    lat_start = time.perf_counter()
    for s in sample_texts[5:]:
        _ = model.predict_proba(vectorizer.transform([clean_for_classical(s)]))
    latency_ms = round(((time.perf_counter() - lat_start) / 100.0) * 1000.0, 3)

    metrics = _compute_metrics(y_true, y_pred, y_prob)
    _save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        "Logistic Regression (TF-IDF) — Confusion Matrix",
        CONFUSION_MATRICES_DIR / "logistic_regression_cm.png",
    )

    return {
        "available": True,
        "model_key": "logistic_regression",
        "display_name": "Logistic Regression",
        "subtitle": "TF-IDF + Linear Classifier",
        "category": "Classical ML",
        "framework": "Scikit-learn",
        "training_duration_sec": meta.get("training_duration_sec"),
        "inference_latency_ms": latency_ms,
        "batch_eval_sec": batch_eval_sec,
        "model_size_mb": _dir_size_mb(LR_MODEL_DIR),
        "val_accuracy": meta.get("val_accuracy"),
        "config": meta.get("config", {}),
        **metrics,
    }


def evaluate_lstm(raw_reviews: List[str], y_true: np.ndarray) -> Dict:
    model_path = LSTM_MODEL_DIR / "lstm_model.keras"
    meta_path = LSTM_MODEL_DIR / "metadata.json"

    if not model_path.exists() or not (LSTM_MODEL_DIR / "tokenizer.json").exists():
        return {"available": False, "model_key": "lstm"}

    import tensorflow as tf
    from preprocessing.tokenize import LSTMTextProcessor

    model = tf.keras.models.load_model(model_path)
    processor = LSTMTextProcessor.load(LSTM_MODEL_DIR)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    cleaned = batch_clean(raw_reviews, mode="lstm")
    x_seq = processor.transform(cleaned)

    t_batch0 = time.perf_counter()
    y_prob = model.predict(x_seq, batch_size=256, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    batch_eval_sec = round(time.perf_counter() - t_batch0, 3)

    # Single-sample latency benchmark (50 samples after 5 warmup calls)
    sample_texts = raw_reviews[:55]
    for s in sample_texts[:5]:
        _ = model.predict(processor.transform([clean_for_lstm(s)]), verbose=0)
    lat_start = time.perf_counter()
    for s in sample_texts[5:]:
        _ = model.predict(processor.transform([clean_for_lstm(s)]), verbose=0)
    latency_ms = round(((time.perf_counter() - lat_start) / 50.0) * 1000.0, 3)

    metrics = _compute_metrics(y_true, y_pred, y_prob)
    _save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        "LSTM (Keras) — Confusion Matrix",
        CONFUSION_MATRICES_DIR / "lstm_cm.png",
    )

    return {
        "available": True,
        "model_key": "lstm",
        "display_name": "LSTM",
        "subtitle": "Embedding + Recurrent Neural Net",
        "category": "Deep Learning",
        "framework": "TensorFlow / Keras",
        "training_duration_sec": meta.get("training_duration_sec"),
        "epochs_trained": meta.get("epochs_trained"),
        "inference_latency_ms": latency_ms,
        "batch_eval_sec": batch_eval_sec,
        "model_size_mb": _dir_size_mb(LSTM_MODEL_DIR),
        "val_accuracy": meta.get("best_val_accuracy"),
        "total_params": meta.get("total_params"),
        "config": meta.get("config", {}),
        **metrics,
    }


def evaluate_distilbert(raw_reviews: List[str], y_true: np.ndarray) -> Dict:
    cfg_file = DISTILBERT_MODEL_DIR / "config.json"
    meta_path = DISTILBERT_MODEL_DIR / "metadata.json"

    if not cfg_file.exists():
        return {"available": False, "model_key": "distilbert"}

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_MODEL_DIR)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model = model.to(device)
    model.eval()

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    max_length = meta.get("config", {}).get("max_length", DISTILBERT_CONFIG["max_length"])

    cleaned = batch_clean(raw_reviews, mode="transformer")
    encodings = tokenizer(cleaned, truncation=True, max_length=max_length)
    items = [{k: v[i] for k, v in encodings.items()} for i in range(len(cleaned))]
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(items, batch_size=64 if use_cuda else 16, shuffle=False, collate_fn=collator)

    probs_list: List[np.ndarray] = []
    t_batch0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                logits = model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            probs_list.append(probs)
    batch_eval_sec = round(time.perf_counter() - t_batch0, 3)

    y_prob = np.concatenate(probs_list)
    y_pred = (y_prob >= 0.5).astype(int)

    # Single-sample latency benchmark (100 samples after 5 warmup calls)
    def _infer_one(text: str):
        enc = tokenizer(
            clean_for_transformer(text),
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                logits = model(**enc).logits
            return torch.softmax(logits.float(), dim=-1)[0, 1].item()

    sample_texts = raw_reviews[:105]
    for s in sample_texts[:5]:
        _ = _infer_one(s)
    if use_cuda:
        torch.cuda.synchronize()
    lat_start = time.perf_counter()
    for s in sample_texts[5:]:
        _ = _infer_one(s)
    if use_cuda:
        torch.cuda.synchronize()
    latency_ms = round(((time.perf_counter() - lat_start) / 100.0) * 1000.0, 3)

    metrics = _compute_metrics(y_true, y_pred, y_prob)
    _save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        "DistilBERT (Transformer) — Confusion Matrix",
        CONFUSION_MATRICES_DIR / "distilbert_cm.png",
    )

    return {
        "available": True,
        "model_key": "distilbert",
        "display_name": "DistilBERT",
        "subtitle": "Fine-Tuned Transformer",
        "category": "Transformer NLP",
        "framework": "Hugging Face / PyTorch",
        "device": meta.get("device", str(device)),
        "training_duration_sec": meta.get("training_duration_sec"),
        "epochs_trained": meta.get("epochs_trained"),
        "inference_latency_ms": latency_ms,
        "batch_eval_sec": batch_eval_sec,
        "model_size_mb": _dir_size_mb(DISTILBERT_MODEL_DIR),
        "val_accuracy": meta.get("best_val_accuracy"),
        "total_params": meta.get("total_params"),
        "config": meta.get("config", {}),
        **metrics,
    }


def _generate_comparison_charts(models_data: Dict[str, Dict]) -> None:
    available = [m for m in models_data.values() if m.get("available")]
    if not available:
        return

    plt.style.use("dark_background")
    names = [m["display_name"] for m in available]
    colors = ["#38bdf8", "#8b5cf6", "#34d399"][: len(available)]

    # 1. Classification Metrics Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f1219")
    ax.set_facecolor("#0f1219")

    x = np.arange(len(names))
    width = 0.18
    metric_keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-Score")]
    bar_colors = ["#6366f1", "#38bdf8", "#a855f7", "#10b981"]

    for idx, (m_key, m_label) in enumerate(metric_keys):
        vals = [m[m_key] * 100 for m in available]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_label, color=bar_colors[idx], alpha=0.92)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#e5e7eb")

    ax.set_ylim(50, 102)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, color="#f3f4f6")
    ax.set_ylabel("Score (%)", fontsize=10, color="#9ca3af")
    ax.set_title("Model Performance on Held-Out IMDB Test Set (25,000 Reviews)", fontsize=12, fontweight="bold", color="#f3f4f6", pad=12)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS_DIR / "metrics_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Latency & Training Duration Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=150)
    fig.patch.set_facecolor("#0f1219")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f1219")
        ax.grid(axis="y", alpha=0.15)

    train_times = [m.get("training_duration_sec") or 0 for m in available]
    latencies = [m.get("inference_latency_ms") or 0 for m in available]

    bars1 = ax1.bar(names, train_times, color=colors, width=0.5)
    ax1.set_title("Training Duration (seconds)", fontsize=11, fontweight="bold", color="#f3f4f6")
    ax1.set_ylabel("Seconds", color="#9ca3af")
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}s", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color="#e5e7eb")

    bars2 = ax2.bar(names, latencies, color=colors, width=0.5)
    ax2.set_title("Single-Review Inference Latency (ms)", fontsize=11, fontweight="bold", color="#f3f4f6")
    ax2.set_ylabel("Milliseconds", color="#9ca3af")
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}ms", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color="#e5e7eb")

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "speed_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def run_full_evaluation() -> Dict:
    """Evaluate all available trained models on the identical IMDB held-out test set."""
    _, test_df, audit = load_imdb_dataset()
    compute_and_save_dataset_stats(force_recompute=False)

    raw_reviews = test_df["review"].tolist()
    y_true = test_df["label"].to_numpy(dtype=int)

    results = {
        "logistic_regression": evaluate_logistic_regression(raw_reviews, y_true),
        "lstm": evaluate_lstm(raw_reviews, y_true),
        "distilbert": evaluate_distilbert(raw_reviews, y_true),
    }

    _generate_comparison_charts(results)

    available_models = [m for m in results.values() if m.get("available")]
    best_model = max(available_models, key=lambda m: m["f1_score"])["model_key"] if available_models else None
    fastest_model = min(available_models, key=lambda m: m["inference_latency_ms"])["model_key"] if available_models else None

    payload = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_set_size": int(len(test_df)),
        "dataset_audit": audit,
        "best_accuracy_model": best_model,
        "fastest_inference_model": fastest_model,
        "models": results,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Evaluate] Saved metrics to {METRICS_PATH}")
    return payload


if __name__ == "__main__":
    summary = run_full_evaluation()
    print(json.dumps(summary, indent=2))
