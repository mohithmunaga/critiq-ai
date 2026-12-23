"""Train Model 2: Deep Learning (Keras Embedding + LSTM Classifier)."""

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Embedding, Input, LSTM, SpatialDropout1D
from tensorflow.keras.optimizers import Adam

from config import LSTM_CONFIG, LSTM_MODEL_DIR, RANDOM_SEED
from preprocessing.clean_text import batch_clean
from preprocessing.dataset_loader import get_train_val_split, load_imdb_dataset
from preprocessing.tokenize import LSTMTextProcessor


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _dir_size_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def build_lstm_model(
    vocab_size: int,
    max_sequence_length: int,
    embedding_dim: int,
    lstm_units: int,
    dropout_rate: float,
    learning_rate: float,
) -> tf.keras.Model:
    """Construct the Keras LSTM binary sentiment classifier."""
    model = Sequential(
        [
            Input(shape=(max_sequence_length,), name="token_ids"),
            Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                mask_zero=False,
                name="word_embedding",
            ),
            SpatialDropout1D(0.35, name="embedding_spatial_dropout"),
            LSTM(lstm_units, dropout=0.25, name="lstm_encoder"),
            Dropout(dropout_rate, name="regularization_dropout"),
            Dense(32, activation="relu", name="dense_projection"),
            Dropout(dropout_rate * 0.5, name="head_dropout"),
            Dense(1, activation="sigmoid", name="sentiment_sigmoid"),
        ],
        name="sentiment_lstm",
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_lstm_model(
    vocab_size: int = LSTM_CONFIG["vocab_size"],
    max_sequence_length: int = LSTM_CONFIG["max_sequence_length"],
    embedding_dim: int = LSTM_CONFIG["embedding_dim"],
    lstm_units: int = LSTM_CONFIG["lstm_units"],
    dropout_rate: float = LSTM_CONFIG["dropout_rate"],
    batch_size: int = LSTM_CONFIG["batch_size"],
    epochs: int = LSTM_CONFIG["epochs"],
    learning_rate: float = LSTM_CONFIG["learning_rate"],
    patience: int = LSTM_CONFIG["patience"],
) -> dict:
    """Train LSTM classifier on IMDB train/val split with early stopping & checkpointing."""
    _set_seeds(RANDOM_SEED)

    train_df, _, audit = load_imdb_dataset()
    tr_df, val_df = get_train_val_split(train_df)

    x_tr_clean = batch_clean(tr_df["review"], mode="lstm")
    x_val_clean = batch_clean(val_df["review"], mode="lstm")
    y_tr = tr_df["label"].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.float32)

    processor = LSTMTextProcessor(
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
    )
    x_tr_seq = processor.fit_transform(x_tr_clean)
    x_val_seq = processor.transform(x_val_clean)

    LSTM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    processor.save(LSTM_MODEL_DIR)

    model = build_lstm_model(
        vocab_size=processor.effective_vocab_size,
        max_sequence_length=max_sequence_length,
        embedding_dim=embedding_dim,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
    )

    checkpoint_path = LSTM_MODEL_DIR / "lstm_model.keras"
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    start_time = time.perf_counter()
    history = model.fit(
        x_tr_seq,
        y_tr,
        validation_data=(x_val_seq, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    training_duration_sec = round(time.perf_counter() - start_time, 3)

    # Ensure best restored weights are saved to checkpoint_path
    model.save(checkpoint_path)

    hist_dict = {k: [round(float(v), 5) for v in vals] for k, vals in history.history.items()}
    best_epoch_idx = int(np.argmin(history.history["val_loss"]))
    best_val_loss = float(history.history["val_loss"][best_epoch_idx])
    best_val_acc = float(history.history["val_accuracy"][best_epoch_idx])

    gpus = tf.config.list_physical_devices("GPU")
    device_name = gpus[0].name if gpus else "CPU"

    (LSTM_MODEL_DIR / "history.json").write_text(json.dumps(hist_dict, indent=2), encoding="utf-8")

    metadata = {
        "model_key": "lstm",
        "display_name": "LSTM (Keras Deep Learning)",
        "framework": "tensorflow/keras",
        "device": device_name,
        "training_duration_sec": training_duration_sec,
        "epochs_configured": epochs,
        "epochs_trained": len(hist_dict["loss"]),
        "best_epoch": best_epoch_idx + 1,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_accuracy": round(best_val_acc, 4),
        "train_samples": int(len(tr_df)),
        "val_samples": int(len(val_df)),
        "effective_vocab_size": processor.effective_vocab_size,
        "total_params": int(model.count_params()),
        "model_size_bytes": _dir_size_bytes(LSTM_MODEL_DIR),
        "config": {
            "vocab_size": vocab_size,
            "max_sequence_length": max_sequence_length,
            "embedding_dim": embedding_dim,
            "lstm_units": lstm_units,
            "dropout_rate": dropout_rate,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "patience": patience,
        },
        "dataset_audit": audit,
    }
    (LSTM_MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[LSTM] Trained {metadata['epochs_trained']} epochs in {training_duration_sec}s "
        f"| Best Val Acc: {best_val_acc:.4f} | Best Val Loss: {best_val_loss:.4f}"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Keras LSTM sentiment classifier.")
    parser.add_argument("--vocab-size", type=int, default=LSTM_CONFIG["vocab_size"])
    parser.add_argument("--max-len", type=int, default=LSTM_CONFIG["max_sequence_length"])
    parser.add_argument("--embedding-dim", type=int, default=LSTM_CONFIG["embedding_dim"])
    parser.add_argument("--lstm-units", type=int, default=LSTM_CONFIG["lstm_units"])
    parser.add_argument("--dropout", type=float, default=LSTM_CONFIG["dropout_rate"])
    parser.add_argument("--batch-size", type=int, default=LSTM_CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=LSTM_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=LSTM_CONFIG["learning_rate"])
    parser.add_argument("--patience", type=int, default=LSTM_CONFIG["patience"])
    args = parser.parse_args()

    train_lstm_model(
        vocab_size=args.vocab_size,
        max_sequence_length=args.max_len,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        dropout_rate=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
    )
