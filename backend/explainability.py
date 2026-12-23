"""Model explainability services: TF-IDF feature weights & DistilBERT gradient attributions."""

import json
from typing import Dict, List

import numpy as np

from config import EXPLAINABILITY_PATH
from preprocessing.clean_text import clean_for_classical, clean_for_transformer

EXPLAINABILITY_DISCLAIMER = (
    "Model attributions reflect statistical correlations and local gradient sensitivity "
    "learned from the IMDB training corpus. They highlight which tokens influenced the model's "
    "decision boundary, rather than guaranteed causal or human-level semantic reasoning."
)


def get_global_tfidf_summary(registry=None) -> Dict:
    """Return top global positive and negative TF-IDF features from Logistic Regression."""
    if EXPLAINABILITY_PATH.exists():
        data = json.loads(EXPLAINABILITY_PATH.read_text(encoding="utf-8"))
        data["disclaimer"] = EXPLAINABILITY_DISCLAIMER
        return data

    if registry and registry.is_available("logistic_regression"):
        lr_model = registry.lr_model
        vectorizer = registry.lr_vectorizer
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = lr_model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-25:][::-1]
        top_neg_idx = np.argsort(coefs)[:25]
        return {
            "model": "logistic_regression",
            "vocabulary_size": int(len(feature_names)),
            "intercept": round(float(lr_model.intercept_[0]), 5),
            "top_positive_features": [
                {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 5)}
                for i in top_pos_idx
            ],
            "top_negative_features": [
                {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 5)}
                for i in top_neg_idx
            ],
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
        }

    return {"available": False, "disclaimer": EXPLAINABILITY_DISCLAIMER}


def explain_logistic_regression_text(text: str, lr_model, vectorizer, top_k: int = 12) -> Dict:
    """Compute exact per-term TF-IDF * coefficient contributions for a single review."""
    cleaned = clean_for_classical(text)
    vec = vectorizer.transform([cleaned])
    feature_names = vectorizer.get_feature_names_out()
    coefs = lr_model.coef_[0]
    intercept = float(lr_model.intercept_[0])

    indices = vec.indices
    values = vec.data

    contributions = []
    for idx, tfidf_val in zip(indices, values):
        contrib = float(tfidf_val * coefs[idx])
        contributions.append(
            {
                "term": str(feature_names[idx]),
                "tfidf": round(float(tfidf_val), 4),
                "weight": round(float(coefs[idx]), 4),
                "contribution": round(contrib, 5),
            }
        )

    pos_contribs = sorted(
        [c for c in contributions if c["contribution"] > 0],
        key=lambda x: x["contribution"],
        reverse=True,
    )[:top_k]
    neg_contribs = sorted(
        [c for c in contributions if c["contribution"] < 0],
        key=lambda x: x["contribution"],
    )[:top_k]

    log_odds = intercept + sum(c["contribution"] for c in contributions)
    prob_pos = float(1.0 / (1.0 + np.exp(-log_odds)))

    return {
        "available": True,
        "sentiment": "Positive" if prob_pos >= 0.5 else "Negative",
        "positive_prob": round(prob_pos, 4),
        "intercept": round(intercept, 4),
        "log_odds": round(float(log_odds), 4),
        "positive_contributors": pos_contribs,
        "negative_contributors": neg_contribs,
        "all_top_contributors": sorted(
            contributions, key=lambda x: abs(x["contribution"]), reverse=True
        )[:20],
    }


def explain_distilbert_text(text: str, model, tokenizer, device, max_length: int = 256) -> Dict:
    """Compute Input x Gradient signed token attributions relative to Positive vs Negative logit."""
    import torch

    cleaned = clean_for_transformer(text)
    enc = tokenizer(
        cleaned,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    embedding_layer = model.distilbert.embeddings.word_embeddings
    inputs_embeds = embedding_layer(input_ids).detach().clone()
    inputs_embeds.requires_grad_(True)

    model.zero_grad(set_to_none=True)
    outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    logits = outputs.logits[0]
    probs = torch.softmax(logits.detach(), dim=-1)

    # Differentiate margin (Positive logit - Negative logit) so sign indicates polarity direction
    margin = logits[1] - logits[0]
    margin.backward()

    grads = inputs_embeds.grad[0]
    token_scores = (grads * inputs_embeds[0]).sum(dim=-1).detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())

    # Merge WordPiece subword tokens into readable words
    merged: List[Dict] = []
    for tok, score in zip(tokens, token_scores):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if tok.startswith("##") and merged:
            merged[-1]["token"] += tok[2:]
            merged[-1]["raw_score"] += float(score)
        else:
            merged.append({"token": tok, "raw_score": float(score)})

    max_abs = max((abs(m["raw_score"]) for m in merged), default=1.0) or 1.0
    for m in merged:
        m["score"] = round(m["raw_score"] / max_abs, 4)
        del m["raw_score"]

    pos_prob = float(probs[1].item())
    return {
        "available": True,
        "method": "Input x Gradient (Embedding Saliency on Positive-Negative Logit Margin)",
        "sentiment": "Positive" if pos_prob >= 0.5 else "Negative",
        "positive_prob": round(pos_prob, 4),
        "tokens": merged[:120],
    }


def explain_text_all(text: str, registry) -> Dict:
    """Run local explainability across Logistic Regression and DistilBERT."""
    result = {
        "text": text,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
        "logistic_regression": {"available": False},
        "distilbert": {"available": False},
    }

    if registry.is_available("logistic_regression"):
        result["logistic_regression"] = explain_logistic_regression_text(
            text, registry.lr_model, registry.lr_vectorizer
        )

    if registry.is_available("distilbert"):
        result["distilbert"] = explain_distilbert_text(
            text,
            registry.distilbert_model,
            registry.distilbert_tokenizer,
            registry.distilbert_device,
            registry.distilbert_max_length,
        )

    return result
