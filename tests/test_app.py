"""Automated test suite for CritiQ AI preprocessing, database, and Flask API."""

import io
import json
from pathlib import Path

import pytest

from app import create_app
from backend.database import clear_history, get_history, init_db, save_prediction
from backend.predictor import normalize_model_key, validate_text
from config import MAX_INPUT_CHARS
from preprocessing.clean_text import clean_base_text, clean_for_classical, clean_for_transformer


def test_text_cleaning():
    raw = "Amazing film!<br /><br />Watch it at https://example.com &amp; enjoy!"
    assert clean_base_text(raw) == "Amazing film! Watch it at & enjoy!"
    assert clean_for_classical(raw) == "amazing film watch it at enjoy"
    assert clean_for_transformer(raw) == "Amazing film! Watch it at & enjoy!"


def test_input_validation():
    assert validate_text("  Great movie  ") == "Great movie"
    with pytest.raises(ValueError):
        validate_text("")
    with pytest.raises(ValueError):
        validate_text("a")
    with pytest.raises(ValueError):
        validate_text("x" * (MAX_INPUT_CHARS + 1))
    with pytest.raises(ValueError):
        validate_text(None)


def test_model_key_normalization():
    assert normalize_model_key("lr") == "logistic_regression"
    assert normalize_model_key("LSTM") == "lstm"
    assert normalize_model_key("DistilBERT") == "distilbert"
    with pytest.raises(ValueError):
        normalize_model_key("unknown_model")


def test_sqlite_history_roundtrip(tmp_path: Path):
    db_file = tmp_path / "test_sentiment.db"
    init_db(db_file)
    row = save_prediction(
        input_text="Fantastic acting and gripping direction.",
        predicted_sentiment="Positive",
        model_used="logistic_regression",
        confidence=94.2,
        positive_prob=0.942,
        negative_prob=0.058,
        latency_ms=1.5,
        db_path=db_file,
    )
    assert row["id"] == 1
    rows = get_history(search="acting", sentiment="Positive", model="logistic_regression", db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["confidence"] == 94.2

    deleted = clear_history(db_file)
    assert deleted == 1
    assert get_history(db_path=db_file) == []


@pytest.fixture(scope="module")
def client():
    flask_app = create_app(load_models=True)
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_health_and_metadata_endpoints(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["models_loaded"] == 3
    assert data["metrics_evaluated"] is True
    assert data["analytics_ready"] is True

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.get_json()
    assert metrics["test_set_size"] == 25000
    for key in ["logistic_regression", "lstm", "distilbert"]:
        assert metrics["models"][key]["available"] is True
        assert 0.7 <= metrics["models"][key]["accuracy"] <= 1.0

    analytics_resp = client.get("/api/analytics")
    assert analytics_resp.status_code == 200
    analytics = analytics_resp.get_json()
    assert analytics["total_reviews_raw"] == 50000


def test_predict_compare_and_explain_endpoints(client):
    sample = "The movie was absolutely fantastic. The acting and storyline were amazing."

    # Single prediction
    for model_key in ["logistic_regression", "lstm", "distilbert"]:
        resp = client.post(
            "/api/predict",
            data=json.dumps({"text": sample, "model": model_key, "save_history": False}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["success"] is True
        assert body["prediction"]["sentiment"] == "Positive"
        assert body["prediction"]["confidence"] > 50.0

    # Side-by-side comparison
    comp_resp = client.post(
        "/api/compare",
        data=json.dumps({"text": sample, "save_history": False}),
        content_type="application/json",
    )
    assert comp_resp.status_code == 200
    comp = comp_resp.get_json()["comparison"]
    assert comp["summary"]["models_run"] == 3
    assert comp["summary"]["consensus_sentiment"] == "Positive"

    # Empty input rejection
    bad_resp = client.post(
        "/api/predict",
        data=json.dumps({"text": "   ", "model": "distilbert"}),
        content_type="application/json",
    )
    assert bad_resp.status_code == 400

    # Explainability
    exp_resp = client.post(
        "/api/explain",
        data=json.dumps({"text": sample}),
        content_type="application/json",
    )
    assert exp_resp.status_code == 200
    exp_data = exp_resp.get_json()["explanation"]
    assert exp_data["logistic_regression"]["available"] is True
    assert exp_data["distilbert"]["available"] is True
    assert len(exp_data["distilbert"]["tokens"]) > 0

    # Batch CSV upload
    csv_bytes = b"review\nFantastic cinematography and brilliant cast!\nTerrible pacing and awful script.\n"
    batch_resp = client.post(
        "/api/batch-predict",
        data={"file": (io.BytesIO(csv_bytes), "reviews.csv"), "model": "logistic_regression"},
        content_type="multipart/form-data",
    )
    assert batch_resp.status_code == 200
    batch_json = batch_resp.get_json()
    assert batch_json["total_processed"] == 2
    assert batch_json["positive_count"] == 1
    assert batch_json["negative_count"] == 1
