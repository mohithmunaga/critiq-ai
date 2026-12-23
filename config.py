"""Central configuration for CritiQ AI."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras"))

DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "evaluation"
CONFUSION_MATRICES_DIR = EVALUATION_DIR / "confusion_matrices"
CHARTS_DIR = EVALUATION_DIR / "charts"
DATABASE_DIR = BASE_DIR / "database"
FRONTEND_DIR = BASE_DIR / "frontend"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"

LR_MODEL_DIR = MODELS_DIR / "logistic_regression"
LSTM_MODEL_DIR = MODELS_DIR / "lstm"
DISTILBERT_MODEL_DIR = MODELS_DIR / "distilbert"

DB_PATH = DATABASE_DIR / "sentiment.db"
METRICS_PATH = EVALUATION_DIR / "metrics.json"
DATASET_STATS_PATH = EVALUATION_DIR / "dataset_stats.json"
EXPLAINABILITY_PATH = EVALUATION_DIR / "explainability_summary.json"

# Reproducibility
RANDOM_SEED = 42

# Input validation
MAX_INPUT_CHARS = 15000
MIN_INPUT_CHARS = 2

# Dataset split configuration (IMDB 50,000 total: 25,000 train / 25,000 test)
TRAIN_SPLIT_SIZE = 25000
TEST_SPLIT_SIZE = 25000
VAL_RATIO_FROM_TRAIN = 0.1  # 10% of train split (2,500) for validation/early stopping

# Model 1: Classical ML (TF-IDF + Logistic Regression)
LR_CONFIG = {
    "max_features": 50000,
    "ngram_range": (1, 2),
    "C": 1.5,
    "max_iter": 1000,
    "sublinear_tf": True,
}

# Model 2: Deep Learning (LSTM)
LSTM_CONFIG = {
    "vocab_size": 15000,
    "max_sequence_length": 256,
    "embedding_dim": 64,
    "lstm_units": 64,
    "dropout_rate": 0.5,
    "recurrent_dropout": 0.0,
    "batch_size": 128,
    "epochs": 8,
    "learning_rate": 5e-4,
    "patience": 2,
}

# Model 3: Transformer (DistilBERT)
DISTILBERT_CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_length": 256,
    "batch_size_gpu": 32,
    "batch_size_cpu": 8,
    "epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
}

# Ensure runtime directories exist
for _dir in [
    DATASETS_DIR,
    LR_MODEL_DIR,
    LSTM_MODEL_DIR,
    DISTILBERT_MODEL_DIR,
    CONFUSION_MATRICES_DIR,
    CHARTS_DIR,
    DATABASE_DIR,
    STATIC_DIR / "images",
]:
    _dir.mkdir(parents=True, exist_ok=True)
