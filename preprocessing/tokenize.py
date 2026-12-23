"""Tokenization and sequence padding helpers for the LSTM sentiment classifier."""

import json
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json


class LSTMTextProcessor:
    """Encapsulates Keras Tokenizer vocabulary fitting, serialization, and padding."""

    def __init__(self, vocab_size: int = 25000, max_sequence_length: int = 256, oov_token: str = "<OOV>"):
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.oov_token = oov_token
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token, lower=True)

    def fit(self, texts: Iterable[str]) -> "LSTMTextProcessor":
        """Fit tokenizer vocabulary strictly on training texts."""
        self.tokenizer.fit_on_texts(list(texts))
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        """Convert texts to padded integer sequences of fixed length."""
        sequences = self.tokenizer.texts_to_sequences(list(texts))
        return pad_sequences(
            sequences,
            maxlen=self.max_sequence_length,
            padding="pre",
            truncating="post",
        )

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        """Fit on training texts and return padded sequences."""
        text_list = list(texts)
        self.fit(text_list)
        return self.transform(text_list)

    @property
    def effective_vocab_size(self) -> int:
        """Return embedding vocabulary size bounded by configured vocab_size."""
        return min(self.vocab_size, len(self.tokenizer.word_index) + 1)

    def save(self, directory: Path) -> Tuple[Path, Path]:
        """Persist tokenizer JSON and processor config to directory."""
        directory.mkdir(parents=True, exist_ok=True)
        tok_path = directory / "tokenizer.json"
        cfg_path = directory / "tokenizer_config.json"

        tok_path.write_text(self.tokenizer.to_json(), encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "vocab_size": self.vocab_size,
                    "max_sequence_length": self.max_sequence_length,
                    "oov_token": self.oov_token,
                    "total_discovered_tokens": len(self.tokenizer.word_index),
                    "effective_vocab_size": self.effective_vocab_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return tok_path, cfg_path

    @classmethod
    def load(cls, directory: Path) -> "LSTMTextProcessor":
        """Load a previously saved LSTMTextProcessor from directory."""
        tok_path = directory / "tokenizer.json"
        cfg_path = directory / "tokenizer_config.json"
        if not tok_path.exists() or not cfg_path.exists():
            raise FileNotFoundError(f"LSTM tokenizer artifacts not found in {directory}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        instance = cls(
            vocab_size=cfg["vocab_size"],
            max_sequence_length=cfg["max_sequence_length"],
            oov_token=cfg.get("oov_token", "<OOV>"),
        )
        instance.tokenizer = tokenizer_from_json(tok_path.read_text(encoding="utf-8"))
        return instance
