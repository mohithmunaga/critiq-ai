"""Train Model 3: Transformer-based NLP (Hugging Face DistilBERT)."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from config import DISTILBERT_CONFIG, DISTILBERT_MODEL_DIR, RANDOM_SEED
from preprocessing.clean_text import batch_clean
from preprocessing.dataset_loader import get_train_val_split, load_imdb_dataset


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dir_size_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


class TokenizedReviewDataset(Dataset):
    """Lightweight PyTorch Dataset holding pre-tokenized review encodings."""

    def __init__(self, encodings: Dict[str, List[List[int]]], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


@torch.no_grad()
def _evaluate_loader(model, loader: DataLoader, device: torch.device, use_amp: bool) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(**batch)
        loss = outputs.loss
        preds = torch.argmax(outputs.logits, dim=-1)
        batch_size = batch["labels"].size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((preds == batch["labels"]).sum().item())
        total += batch_size

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def train_distilbert_model(
    model_name: str = DISTILBERT_CONFIG["model_name"],
    max_length: int = DISTILBERT_CONFIG["max_length"],
    batch_size: int | None = None,
    epochs: int = DISTILBERT_CONFIG["epochs"],
    learning_rate: float = DISTILBERT_CONFIG["learning_rate"],
    weight_decay: float = DISTILBERT_CONFIG["weight_decay"],
    warmup_ratio: float = DISTILBERT_CONFIG["warmup_ratio"],
) -> dict:
    """Fine-tune DistilBERT on IMDB train/val split with GPU/CPU adaptive batching & checkpointing."""
    _set_seeds(RANDOM_SEED)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    chosen_batch_size = batch_size or (
        DISTILBERT_CONFIG["batch_size_gpu"] if use_cuda else DISTILBERT_CONFIG["batch_size_cpu"]
    )
    use_amp = use_cuda

    print(f"[DistilBERT] Device: {device_name} | Batch size: {chosen_batch_size} | AMP: {use_amp}")

    train_df, _, audit = load_imdb_dataset()
    tr_df, val_df = get_train_val_split(train_df)

    x_tr_clean = batch_clean(tr_df["review"], mode="transformer")
    x_val_clean = batch_clean(val_df["review"], mode="transformer")
    y_tr = tr_df["label"].astype(int).tolist()
    y_val = val_df["label"].astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_enc = tokenizer(x_tr_clean, truncation=True, max_length=max_length)
    val_enc = tokenizer(x_val_clean, truncation=True, max_length=max_length)

    tr_ds = TokenizedReviewDataset(tr_enc, y_tr)
    val_ds = TokenizedReviewDataset(val_enc, y_val)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _make_loaders(bs: int):
        return (
            DataLoader(tr_ds, batch_size=bs, shuffle=True, collate_fn=collator, num_workers=0),
            DataLoader(val_ds, batch_size=bs * 2, shuffle=False, collate_fn=collator, num_workers=0),
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "Negative", 1: "Positive"},
        label2id={"Negative": 0, "Positive": 1},
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)

    DISTILBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(DISTILBERT_MODEL_DIR)

    # Adaptive OOM fallback loop (halves batch size if CUDA memory is tight)
    while True:
        try:
            train_loader, val_loader = _make_loaders(chosen_batch_size)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            total_steps = len(train_loader) * epochs
            warmup_steps = int(total_steps * warmup_ratio)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            best_val_loss = float("inf")
            best_val_acc = 0.0
            best_epoch = 0
            history = []

            start_time = time.perf_counter()
            for epoch in range(1, epochs + 1):
                model.train()
                running_loss = 0.0
                seen = 0
                for step_idx, batch in enumerate(train_loader, start=1):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    optimizer.zero_grad(set_to_none=True)

                    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                        outputs = model(**batch)
                        loss = outputs.loss

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()

                    bs_cur = batch["labels"].size(0)
                    running_loss += float(loss.item()) * bs_cur
                    seen += bs_cur

                    if step_idx % 100 == 0 or step_idx == len(train_loader):
                        print(
                            f"[DistilBERT] Epoch {epoch}/{epochs} | Step {step_idx}/{len(train_loader)} "
                            f"| Train Loss: {running_loss / seen:.4f}"
                        )

                train_loss = running_loss / max(seen, 1)
                val_metrics = _evaluate_loader(model, val_loader, device, use_amp)
                epoch_record = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_metrics["loss"], 4),
                    "val_accuracy": round(val_metrics["accuracy"], 4),
                }
                history.append(epoch_record)
                print(
                    f"[DistilBERT] Epoch {epoch} Complete | Train Loss: {train_loss:.4f} "
                    f"| Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}"
                )

                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    best_val_acc = val_metrics["accuracy"]
                    best_epoch = epoch
                    model.save_pretrained(DISTILBERT_MODEL_DIR)

            training_duration_sec = round(time.perf_counter() - start_time, 3)
            break

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chosen_batch_size > 4:
                chosen_batch_size = max(4, chosen_batch_size // 2)
                print(f"[DistilBERT] CUDA OOM detected; retrying with batch_size={chosen_batch_size}")
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2,
                    id2label={0: "Negative", 1: "Positive"},
                    label2id={"Negative": 0, "Positive": 1},
                )
                if hasattr(model, "use_kernels"):
                    model.use_kernels = False
                model = model.to(device)
            else:
                raise

    (DISTILBERT_MODEL_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    total_params = sum(p.numel() for p in model.parameters())
    metadata = {
        "model_key": "distilbert",
        "display_name": "DistilBERT (Transformer)",
        "framework": "huggingface/pytorch",
        "device": device_name,
        "training_duration_sec": training_duration_sec,
        "epochs_configured": epochs,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_accuracy": round(best_val_acc, 4),
        "train_samples": int(len(tr_df)),
        "val_samples": int(len(val_df)),
        "total_params": int(total_params),
        "model_size_bytes": _dir_size_bytes(DISTILBERT_MODEL_DIR),
        "config": {
            "model_name": model_name,
            "max_length": max_length,
            "batch_size": chosen_batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
        },
        "dataset_audit": audit,
    }
    (DISTILBERT_MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[DistilBERT] Finished in {training_duration_sec}s | Best Epoch: {best_epoch} "
        f"| Best Val Acc: {best_val_acc:.4f}"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT sentiment classifier.")
    parser.add_argument("--max-len", type=int, default=DISTILBERT_CONFIG["max_length"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=DISTILBERT_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=DISTILBERT_CONFIG["learning_rate"])
    args = parser.parse_args()

    train_distilbert_model(
        max_length=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
    )
