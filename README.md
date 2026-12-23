# CritiQ AI — Classical ML vs Deep Learning vs Transformers

**CritiQ AI** is an end-to-end NLP research and sentiment analysis platform comparing three generations of machine learning architectures on the **50,000-review Stanford IMDB Movie Reviews benchmark**:

1. **Classical Machine Learning** — TF-IDF Vectorizer + Logistic Regression (`scikit-learn`)
2. **Deep Learning** — Learned Word Embeddings + LSTM (`TensorFlow / Keras`)
3. **Transformer NLP** — Fine-Tuned DistilBERT (`Hugging Face Transformers / PyTorch`)

---

## Problem Statement & Objectives

Sentiment classification spans dramatically different modeling paradigms—from sparse lexical n-grams to recurrent sequence networks and pretrained bidirectional self-attention transformers. CritiQ AI implements a **strictly fair, leak-free experimental pipeline** where all three model families are trained solely on the IMDB training split and evaluated on the identical **25,000 held-out test reviews**.

Key capabilities:
- **Interactive Sentiment Analysis Studio** with single-model and 3-way side-by-side comparison modes, plus batch `.csv`/`.txt` review analysis.
- **Model Comparison Dashboard** displaying real test Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrices, training duration, single-review inference latency, and artifact size.
- **Model Explainability** with per-term TF-IDF linear contributions (Logistic Regression) and `Input × Gradient` token attributions (DistilBERT).
- **Dataset Analytics** reporting corpus balance, length distributions, top domain tokens, and preprocessing audit logs.
- **SQLite Prediction History** with search, sentiment/model filtering, and audit clearing.

---

## Dataset & Preprocessing Methodology

- **Source**: Stanford IMDB Movie Reviews (`stanfordnlp/imdb`, `aclImdb v1`)
- **Raw Corpus**: 50,000 reviews (`25,000` train / `25,000` test, balanced 50/50 Positive/Negative)
- **Hygiene & Leak Prevention**:
  - Missing/empty check: `0` missing rows found.
  - Intra-train deduplication: `98` duplicate training reviews removed → `24,902` unique training reviews (`12,471` Positive / `12,431` Negative).
  - Stratified `90/10` train/validation split (`seed=42`) used for hyperparameter validation, early stopping, and checkpoint selection.
  - Canonical `25,000` test reviews (`12,500` Positive / `12,500` Negative) never touched during vocabulary fitting, TF-IDF IDF estimation, or training.
- **Corpus Length Stats**: Mean `228.97` words (`1,287.4` chars), Median `172` words, 90th percentile `447` words, Max `2,459` words.
- **Model-Specific Cleaning**:
  - *Logistic Regression & LSTM*: HTML entity decoding, HTML/URL stripping, lowercasing, punctuation normalization.
  - *DistilBERT*: HTML/URL stripping and whitespace normalization while preserving natural punctuation for WordPiece tokenization.

---

## Model Architectures

| Model | Paradigm | Key Configuration | Parameters / Features |
|---|---|---|---|
| **Logistic Regression** | Classical ML | Sublinear TF-IDF `(1, 2)` n-grams, `max_features=50,000`, `C=1.5` | `50,000` sparse features |
| **LSTM** | Deep Learning | `Embedding(15000, 64)` → `SpatialDropout1D(0.35)` → `LSTM(64, dropout=0.25)` → `Dropout(0.5)` → `Dense(32, relu)` → `Sigmoid`, `max_len=256` (pre-padded) | `995,137` trainable params |
| **DistilBERT** | Transformer NLP | `distilbert-base-uncased` fine-tuned with `AdamW (lr=2e-5)`, linear warmup (`10%`), `max_len=256`, mixed precision (`AMP`) | `66,955,010` params |

---

## Experimental Results (25,000 Held-Out Test Reviews)

All metrics below were measured by `training/evaluate.py` on the exact same 25,000 IMDB test reviews (`NVIDIA GeForce RTX 3070 Ti Laptop GPU` for DistilBERT; CPU for Logistic Regression and LSTM):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time | Latency / Review | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (TF-IDF)** | **90.30%** | 90.00% | 90.67% | 90.33% | 0.9651 | **16.56 s** | **1.42 ms** | **0.95 MB** |
| **LSTM (Keras)** | 85.64% | 87.87% | 82.69% | 85.20% | 0.9330 | 167.99 s | 85.97 ms | 18.29 MB |
| **DistilBERT (Transformer)** | **91.30%** | 89.82% | **93.14%** | **91.45%** | **0.9726** | 1015.02 s | 14.76 ms | 256.11 MB |

### Key Research Takeaways
- **DistilBERT** leads on Accuracy (`91.30%`), Recall (`93.14%`), F1 (`91.45%`), and ROC-AUC (`0.9726`) thanks to pretrained contextual attention.
- **TF-IDF + Logistic Regression** achieves remarkably strong `90.30%` accuracy at `1.42 ms/review` (~10× faster than DistilBERT GPU and ~60× faster than CPU LSTM) in under `1 MB`.
- **LSTM trained from scratch** (`85.64%`) trails bigram TF-IDF on long movie reviews due to training embeddings from scratch on ~22.4k reviews and sequential gradient bottlenecks over 256 timesteps.

### Dashboard & Evaluation Visualizations

![CritiQ AI Overview Dashboard](frontend/static/images/dashboard_apple_3d.png)
![Model Metrics Comparison](evaluation/charts/metrics_comparison.png)
![Speed and Latency Comparison](evaluation/charts/speed_comparison.png)

---

## Installation & Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CUDA-enabled PyTorch (optional for GPU acceleration) and project dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Training & Evaluation

Run the full end-to-end pipeline or individual stages:

```powershell
# Full pipeline (dataset download + all 3 models + unified evaluation)
python train_all.py

# Or run individual stages:
python -m preprocessing.dataset_loader
python -m training.train_classical
python -m training.train_lstm
python -m training.train_distilbert
python -m training.evaluate
```

---

## Starting the Web Application

```powershell
# Load saved models once at startup and serve Flask dashboard on http://127.0.0.1:5000
python app.py
```

Run automated tests:

```powershell
pytest -v tests/test_app.py
```

---

## REST API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Server health, loaded model availability, and device info |
| `POST` | `/api/predict` | Single-model sentiment prediction (`{"text": "...", "model": "distilbert"}`) |
| `POST` | `/api/compare` | Side-by-side prediction across Logistic Regression, LSTM, and DistilBERT |
| `POST` | `/api/batch-predict` | Multipart upload of `.csv` or `.txt` reviews for batch inference |
| `POST` | `/api/explain` | Local TF-IDF feature contributions & DistilBERT gradient token attributions |
| `GET` | `/api/explain/global` | Top positive & negative TF-IDF weights learned by Logistic Regression |
| `GET` | `/api/metrics` | Evaluated held-out test metrics (`evaluation/metrics.json`) |
| `GET` | `/api/analytics` | IMDB corpus statistics (`evaluation/dataset_stats.json`) |
| `GET` | `/api/history` | Query SQLite prediction history (`search`, `sentiment`, `model`, `limit`) |
| `DELETE` | `/api/history` | Clear SQLite prediction history |

---

## Limitations & Future Improvements

- **Sequence Truncation**: Both LSTM and DistilBERT truncate reviews beyond 256 tokens (`~25%` of IMDB reviews exceed 256 tokens); sliding-window pooling or Longformer/DeBERTa-v3 could recover tail sentiment cues.
- **LSTM Embeddings**: Initializing the LSTM embedding layer with pretrained GloVe/FastText embeddings or using a Bidirectional GRU/LSTM with attention would substantially boost Generation 2 accuracy.
- **Sarcasm & Neutral Class**: The IMDB corpus is strictly binary (`Positive`/`Negative`), so neutral or mixed reviews are forced toward one pole.
- **Attribution Semantics**: TF-IDF weights and gradient saliency reflect local statistical sensitivity rather than guaranteed causal reasoning.
