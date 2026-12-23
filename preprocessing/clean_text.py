"""Text cleaning utilities tailored for Classical ML, LSTM, and Transformer models."""

import html
import re
from typing import Iterable, List

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s']")
_APOSTROPHE_SPACE_RE = re.compile(r"\s+'|'\s+")


def clean_base_text(text: str) -> str:
    """Decode HTML entities, strip HTML tags, remove URLs, and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_for_classical(text: str) -> str:
    """Clean review text for TF-IDF + Logistic Regression."""
    cleaned = clean_base_text(text).lower()
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_SPACE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_for_lstm(text: str) -> str:
    """Clean review text for Keras Tokenizer + LSTM sequence modeling."""
    cleaned = clean_base_text(text).lower()
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_SPACE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_for_transformer(text: str) -> str:
    """Clean review text for DistilBERT while preserving semantic punctuation."""
    return clean_base_text(text)


def batch_clean(texts: Iterable[str], mode: str = "classical") -> List[str]:
    """Apply the selected cleaning pipeline across an iterable of texts."""
    fn_map = {
        "classical": clean_for_classical,
        "lstm": clean_for_lstm,
        "transformer": clean_for_transformer,
        "base": clean_base_text,
    }
    if mode not in fn_map:
        raise ValueError(f"Unsupported cleaning mode '{mode}'. Choose from {list(fn_map)}.")
    fn = fn_map[mode]
    return [fn(t) for t in texts]
