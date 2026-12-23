"""Flask REST API and page routes for CritiQ AI."""

import io
import json

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request

from backend.comparison import compare_models
from backend.database import clear_history, get_history, get_history_summary, save_prediction
from backend.explainability import explain_text_all, get_global_tfidf_summary
from backend.predictor import validate_text
from config import DATASET_STATS_PATH, METRICS_PATH

api_bp = Blueprint("api", __name__, url_prefix="/api")
web_bp = Blueprint("web", __name__)


def _registry():
    return current_app.config["MODEL_REGISTRY"]


@web_bp.route("/")
def index():
    """Render the main CritiQ AI dashboard."""
    return render_template("index.html")


@api_bp.route("/health", methods=["GET"])
def health():
    """Return server health and loaded model availability status."""
    reg = _registry()
    avail = reg.available_models()
    return jsonify(
        {
            "status": "ok" if avail else "degraded",
            "models_loaded": len(avail),
            "total_models": 3,
            "models": reg.status,
            "metrics_evaluated": METRICS_PATH.exists(),
            "analytics_ready": DATASET_STATS_PATH.exists(),
        }
    )


@api_bp.route("/predict", methods=["POST"])
def predict():
    """Predict sentiment using a single selected model and record in SQLite."""
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    model_name = payload.get("model", "distilbert")
    persist = bool(payload.get("save_history", True))

    try:
        reg = _registry()
        result = reg.predict(text, model_name)
        if persist:
            saved = save_prediction(
                input_text=text.strip(),
                predicted_sentiment=result["sentiment"],
                model_used=result["model"],
                confidence=result["confidence"],
                positive_prob=result["positive_prob"],
                negative_prob=result["negative_prob"],
                latency_ms=result["latency_ms"],
            )
            result["history_id"] = saved["id"]
        return jsonify({"success": True, "prediction": result})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"success": False, "error": f"Prediction failed: {exc}"}), 500


@api_bp.route("/compare", methods=["POST"])
def compare():
    """Run identical input text through Logistic Regression, LSTM, and DistilBERT."""
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    persist = bool(payload.get("save_history", True))

    try:
        reg = _registry()
        comparison = compare_models(text, reg)
        if persist:
            for m_key, m_res in comparison["models"].items():
                if m_res.get("available"):
                    save_prediction(
                        input_text=comparison["text"],
                        predicted_sentiment=m_res["sentiment"],
                        model_used=m_key,
                        confidence=m_res["confidence"],
                        positive_prob=m_res["positive_prob"],
                        negative_prob=m_res["negative_prob"],
                        latency_ms=m_res["latency_ms"],
                    )
        return jsonify({"success": True, "comparison": comparison})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"success": False, "error": f"Comparison failed: {exc}"}), 500


@api_bp.route("/batch-predict", methods=["POST"])
def batch_predict():
    """Analyze an uploaded CSV or TXT dataset of reviews using the chosen model."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded under field 'file'."}), 400

    uploaded = request.files["file"]
    model_name = request.form.get("model", "logistic_regression")
    filename = (uploaded.filename or "").lower()

    if not filename:
        return jsonify({"success": False, "error": "Uploaded file has an empty filename."}), 400

    try:
        raw_bytes = uploaded.read()
        content = raw_bytes.decode("utf-8", errors="replace")
        texts = []

        if filename.endswith(".csv"):
            df = pd.read_csv(io.StringIO(content))
            text_col = next(
                (c for c in df.columns if c.strip().lower() in {"review", "text", "comment", "sentence"}),
                df.columns[0] if len(df.columns) > 0 else None,
            )
            if not text_col:
                return jsonify({"success": False, "error": "CSV file contains no readable columns."}), 400
            texts = [str(x).strip() for x in df[text_col].dropna().tolist() if str(x).strip()]
        elif filename.endswith(".txt"):
            texts = [line.strip() for line in content.splitlines() if line.strip()]
        else:
            return jsonify({"success": False, "error": "Only .csv and .txt files are supported."}), 400

        if not texts:
            return jsonify({"success": False, "error": "No valid non-empty text rows found in file."}), 400

        max_rows = 200
        truncated = len(texts) > max_rows
        texts = texts[:max_rows]

        reg = _registry()
        rows = []
        pos_count = 0
        neg_count = 0

        for idx, raw_t in enumerate(texts, start=1):
            try:
                safe_t = validate_text(raw_t[:14000])
                pred = reg.predict(safe_t, model_name)
                if pred["sentiment"] == "Positive":
                    pos_count += 1
                else:
                    neg_count += 1
                rows.append(
                    {
                        "row": idx,
                        "text_preview": safe_t[:160] + ("..." if len(safe_t) > 160 else ""),
                        "sentiment": pred["sentiment"],
                        "confidence": pred["confidence"],
                        "latency_ms": pred["latency_ms"],
                    }
                )
            except ValueError:
                continue

        return jsonify(
            {
                "success": True,
                "model": model_name,
                "total_processed": len(rows),
                "truncated_to_limit": truncated,
                "positive_count": pos_count,
                "negative_count": neg_count,
                "predictions": rows,
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "error": f"Batch processing failed: {exc}"}), 500


@api_bp.route("/metrics", methods=["GET"])
def metrics():
    """Return actual evaluated model metrics from evaluation/metrics.json."""
    if not METRICS_PATH.exists():
        return (
            jsonify(
                {
                    "evaluated": False,
                    "error": "Evaluation has not been executed yet. Run training/evaluate.py.",
                }
            ),
            404,
        )
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    data["evaluated"] = True
    return jsonify(data)


@api_bp.route("/analytics", methods=["GET"])
def analytics():
    """Return actual IMDB dataset statistics from evaluation/dataset_stats.json."""
    if not DATASET_STATS_PATH.exists():
        return (
            jsonify(
                {
                    "ready": False,
                    "error": "Dataset statistics have not been generated yet.",
                }
            ),
            404,
        )
    data = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))
    data["ready"] = True
    return jsonify(data)


@api_bp.route("/explain/global", methods=["GET"])
def explain_global():
    """Return top positive and negative TF-IDF features from Logistic Regression."""
    return jsonify(get_global_tfidf_summary(_registry()))


@api_bp.route("/explain", methods=["POST"])
def explain_local():
    """Compute token/word-level explanations for a specific review."""
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    try:
        validated = validate_text(text)
        reg = _registry()
        return jsonify({"success": True, "explanation": explain_text_all(validated, reg)})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"success": False, "error": f"Explainability failed: {exc}"}), 500


@api_bp.route("/history", methods=["GET"])
def history_list():
    """Fetch stored predictions from SQLite with optional search/sentiment/model filters."""
    search = request.args.get("search", "")
    sentiment = request.args.get("sentiment", "")
    model = request.args.get("model", "")
    limit = request.args.get("limit", 100, type=int)

    records = get_history(search=search, sentiment=sentiment, model=model, limit=limit)
    summary = get_history_summary()
    return jsonify({"success": True, "summary": summary, "records": records})


@api_bp.route("/history", methods=["DELETE"])
def history_clear():
    """Clear all stored prediction history from SQLite."""
    deleted = clear_history()
    return jsonify({"success": True, "deleted_count": deleted})
