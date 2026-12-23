"""Side-by-side comparative prediction service across all available models."""

from typing import Dict

from backend.predictor import MODEL_DISPLAY_NAMES, ModelRegistry, validate_text


def compare_models(text: str, registry: ModelRegistry) -> Dict:
    """Run identical input text through Logistic Regression, LSTM, and DistilBERT."""
    validated_text = validate_text(text)
    ordered_keys = ["logistic_regression", "lstm", "distilbert"]

    results = {}
    sentiments = []
    confidences = []

    for key in ordered_keys:
        if registry.is_available(key):
            pred = registry.predict(validated_text, key)
            results[key] = {"available": True, **pred}
            sentiments.append(pred["sentiment"])
            confidences.append(pred["confidence"])
        else:
            results[key] = {
                "available": False,
                "model": key,
                "display_name": MODEL_DISPLAY_NAMES[key],
                "error": registry.status[key].get("error", "Model unavailable"),
            }

    if not sentiments:
        raise RuntimeError("No trained models are currently available for comparison.")

    pos_votes = sum(1 for s in sentiments if s == "Positive")
    neg_votes = sum(1 for s in sentiments if s == "Negative")
    consensus = "Positive" if pos_votes >= neg_votes else "Negative"
    unanimous = len(set(sentiments)) == 1

    return {
        "text": validated_text,
        "models": results,
        "summary": {
            "models_run": len(sentiments),
            "consensus_sentiment": consensus,
            "unanimous_agreement": unanimous,
            "positive_votes": pos_votes,
            "negative_votes": neg_votes,
            "avg_confidence": round(sum(confidences) / len(confidences), 2),
        },
    }
