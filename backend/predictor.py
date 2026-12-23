"""Model loading and inference registry for CritiQ AI."""

import json
import os
import time
from typing import Dict, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib

from config import (
    DISTILBERT_CONFIG,
    DISTILBERT_MODEL_DIR,
    LR_MODEL_DIR,
    LSTM_MODEL_DIR,
    MAX_INPUT_CHARS,
    MIN_INPUT_CHARS,
)
from preprocessing.clean_text import clean_for_classical, clean_for_lstm, clean_for_transformer

MODEL_ALIASES = {
    "logistic_regression": "logistic_regression",
    "lr": "logistic_regression",
    "classical": "logistic_regression",
    "lstm": "lstm",
    "distilbert": "distilbert",
    "transformer": "distilbert",
}

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression (TF-IDF)",
    "lstm": "LSTM (Deep Learning)",
    "distilbert": "DistilBERT (Transformer)",
}


def validate_text(text: Optional[str]) -> str:
    """Validate and sanitize user review text before inference."""
    if not isinstance(text, str):
        raise ValueError("Input 'text' must be a string.")
    stripped = text.strip()
    if len(stripped) < MIN_INPUT_CHARS:
        raise ValueError(f"Input text is too short (minimum {MIN_INPUT_CHARS} characters).")
    if len(stripped) > MAX_INPUT_CHARS:
        raise ValueError(
            f"Input text exceeds maximum allowed length of {MAX_INPUT_CHARS:,} characters."
        )
    return stripped


def normalize_model_key(model_name: str) -> str:
    """Normalize supported model names."""
    if not isinstance(model_name, str):
        raise ValueError("Model identifier must be a string.")
    key = MODEL_ALIASES.get(model_name.strip().lower())
    if not key:
        raise ValueError(
            f"Unknown model '{model_name}'. Supported models: logistic_regression, lstm, distilbert."
        )
    return key


class ModelRegistry:
    """Loads all trained sentiment models once at startup and serves predictions."""

    def __init__(self) -> None:
        self.status: Dict[str, Dict] = {
            "logistic_regression": {"available": False, "error": "Not loaded yet"},
            "lstm": {"available": False, "error": "Not loaded yet"},
            "distilbert": {"available": False, "error": "Not loaded yet"},
        }
        self.lr_model = None
        self.lr_vectorizer = None

        self.lstm_model = None
        self.lstm_processor = None

        self.distilbert_model = None
        self.distilbert_tokenizer = None
        self.distilbert_device = None
        self.distilbert_max_length = DISTILBERT_CONFIG["max_length"]

    def load_all(self) -> Dict[str, Dict]:
        """Load Logistic Regression, LSTM, and DistilBERT artifacts if present on disk."""
        self._load_logistic_regression()
        self._load_lstm()
        self._load_distilbert()
        return self.status

    def _load_logistic_regression(self) -> None:
        model_path = LR_MODEL_DIR / "model.joblib"
        vec_path = LR_MODEL_DIR / "vectorizer.joblib"
        meta_path = LR_MODEL_DIR / "metadata.json"
        try:
            if not model_path.exists() or not vec_path.exists():
                raise FileNotFoundError("Trained Logistic Regression artifacts not found.")
            self.lr_model = joblib.load(model_path)
            self.lr_vectorizer = joblib.load(vec_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            self.status["logistic_regression"] = {
                "available": True,
                "display_name": MODEL_DISPLAY_NAMES["logistic_regression"],
                "device": "CPU",
                "framework": "scikit-learn",
                "val_accuracy": meta.get("val_accuracy"),
                "error": None,
            }
        except Exception as exc:
            self.lr_model = None
            self.lr_vectorizer = None
            self.status["logistic_regression"] = {
                "available": False,
                "display_name": MODEL_DISPLAY_NAMES["logistic_regression"],
                "error": str(exc),
            }

    def _load_lstm(self) -> None:
        model_path = LSTM_MODEL_DIR / "lstm_model.keras"
        meta_path = LSTM_MODEL_DIR / "metadata.json"
        try:
            if not model_path.exists():
                raise FileNotFoundError("Trained LSTM checkpoint not found.")
            import tensorflow as tf
            from preprocessing.tokenize import LSTMTextProcessor

            self.lstm_model = tf.keras.models.load_model(model_path)
            self.lstm_processor = LSTMTextProcessor.load(LSTM_MODEL_DIR)
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            self.status["lstm"] = {
                "available": True,
                "display_name": MODEL_DISPLAY_NAMES["lstm"],
                "device": meta.get("device", "CPU"),
                "framework": "tensorflow/keras",
                "val_accuracy": meta.get("best_val_accuracy"),
                "error": None,
            }
        except Exception as exc:
            self.lstm_model = None
            self.lstm_processor = None
            self.status["lstm"] = {
                "available": False,
                "display_name": MODEL_DISPLAY_NAMES["lstm"],
                "error": str(exc),
            }

    def _load_distilbert(self) -> None:
        cfg_path = DISTILBERT_MODEL_DIR / "config.json"
        meta_path = DISTILBERT_MODEL_DIR / "metadata.json"
        try:
            if not cfg_path.exists():
                raise FileNotFoundError("Fine-tuned DistilBERT checkpoint not found.")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            device = torch.device("cuda" if use_cuda else "cpu")
            self.distilbert_tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_DIR)
            self.distilbert_model = AutoModelForSequenceClassification.from_pretrained(
                DISTILBERT_MODEL_DIR
            )
            if hasattr(self.distilbert_model, "use_kernels"):
                self.distilbert_model.use_kernels = False
            self.distilbert_model = self.distilbert_model.to(device)
            self.distilbert_model.eval()
            self.distilbert_device = device

            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            self.distilbert_max_length = meta.get("config", {}).get(
                "max_length", DISTILBERT_CONFIG["max_length"]
            )
            device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
            self.status["distilbert"] = {
                "available": True,
                "display_name": MODEL_DISPLAY_NAMES["distilbert"],
                "device": device_label,
                "framework": "huggingface/pytorch",
                "val_accuracy": meta.get("best_val_accuracy"),
                "error": None,
            }
        except Exception as exc:
            self.distilbert_model = None
            self.distilbert_tokenizer = None
            self.status["distilbert"] = {
                "available": False,
                "display_name": MODEL_DISPLAY_NAMES["distilbert"],
                "error": str(exc),
            }

    def is_available(self, model_key: str) -> bool:
        return bool(self.status.get(model_key, {}).get("available"))

    def available_models(self) -> List[str]:
        return [k for k, v in self.status.items() if v.get("available")]

    def predict(self, text: str, model_name: str) -> Dict:
        """Run sentiment inference on a single validated review string."""
        clean_input = validate_text(text)
        model_key = normalize_model_key(model_name)

        if not self.is_available(model_key):
            err = self.status[model_key].get("error", "Model unavailable")
            raise RuntimeError(f"Model '{model_key}' is not loaded: {err}")

        start = time.perf_counter()
        if model_key == "logistic_regression":
            processed = clean_for_classical(clean_input)
            vec = self.lr_vectorizer.transform([processed])
            pos_prob = float(self.lr_model.predict_proba(vec)[0][1])
        elif model_key == "lstm":
            processed = clean_for_lstm(clean_input)
            seq = self.lstm_processor.transform([processed])
            pos_prob = float(self.lstm_model.predict(seq, verbose=0)[0][0])
        elif model_key == "distilbert":
            import torch

            processed = clean_for_transformer(clean_input)
            enc = self.distilbert_tokenizer(
                processed,
                truncation=True,
                max_length=self.distilbert_max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.distilbert_device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.distilbert_model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1)[0]
                pos_prob = float(probs[1].item())
        else:
            raise ValueError(f"Unsupported model '{model_key}'")

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        neg_prob = max(0.0, min(1.0, 1.0 - pos_prob))
        sentiment = "Positive" if pos_prob >= 0.5 else "Negative"
        confidence = round(max(pos_prob, neg_prob) * 100.0, 2)

        return {
            "model": model_key,
            "display_name": MODEL_DISPLAY_NAMES[model_key],
            "sentiment": sentiment,
            "confidence": confidence,
            "positive_prob": round(pos_prob, 4),
            "negative_prob": round(neg_prob, 4),
            "latency_ms": latency_ms,
        }
