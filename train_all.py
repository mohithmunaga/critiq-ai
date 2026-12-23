"""Master pipeline script to prepare IMDB dataset, train all 3 models, and run unified evaluation."""

import argparse

from preprocessing.dataset_loader import compute_and_save_dataset_stats
from training.evaluate import run_full_evaluation
from training.train_classical import train_classical_model
from training.train_distilbert import train_distilbert_model
from training.train_lstm import train_lstm_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CritiQ AI training & evaluation pipeline.")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--skip-distilbert", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    print("=== Phase 1: Dataset Loading & Analytics ===")
    compute_and_save_dataset_stats(force_recompute=False)

    if not args.eval_only:
        if not args.skip_classical:
            print("\n=== Phase 2: Training Classical ML (Logistic Regression + TF-IDF) ===")
            train_classical_model()

        if not args.skip_lstm:
            print("\n=== Phase 3: Training Deep Learning (Keras LSTM) ===")
            train_lstm_model()

        if not args.skip_distilbert:
            print("\n=== Phase 4: Fine-Tuning Transformer (DistilBERT) ===")
            train_distilbert_model()

    print("\n=== Phase 5: Unified Held-Out Test Evaluation ===")
    run_full_evaluation()


if __name__ == "__main__":
    main()
