import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Ensure the src package is importable when running this script.
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer

from arxiv_classifier.models.classical import encode_labels
from arxiv_classifier.models.transformer import (
    select_training_subset,
    train_transformer,
)


def load_configuration():
    config_path = ROOT / "config" / "config.yaml"

    with open(config_path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def verify_training_data(config):
    train_path = ROOT / "data/processed/train.csv"
    validation_path = ROOT / "data/processed/validation.csv"
    vocabulary_path = ROOT / "data/processed/label_vocabulary.json"

    required_paths = [
        train_path,
        validation_path,
        vocabulary_path,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required project file is missing: {path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    with open(vocabulary_path, encoding="utf-8") as file:
        labels = json.load(file)

    for name, dataframe in [
        ("Training", train_df),
        ("Validation", validation_df),
    ]:
        required_columns = {"id", "text", "labels"}
        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{name} data is missing columns: {sorted(missing)}"
            )

    y_train = encode_labels(train_df["labels"], labels)

    train_df, y_train = select_training_subset(
        train_df,
        y_train,
        config["max_train_samples_cpu"],
        config["random_state"],
    )

    missing_labels = [
        label
        for label, count in zip(labels, y_train.sum(axis=0))
        if count == 0
    ]

    if missing_labels:
        raise ValueError(
            f"Training subset is missing labels: {missing_labels}. "
            "Increase the training sample limit."
        )

    print("\nDATA VERIFICATION PASSED")
    print("-" * 45)
    print(f"Training samples available: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"Number of labels: {len(labels)}")
    print(f"Labels: {', '.join(labels)}")

    return train_path, validation_path, vocabulary_path


def main():
    parser = argparse.ArgumentParser(
        description="Train the resource-conscious MiniLM classifier."
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify data and tokenizer without training.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    if args.max_train_samples < 100:
        parser.error("--max-train-samples must be at least 100.")

    if not torch.cuda.is_available():
        torch.set_num_threads(2)

        config = load_configuration()

        # Transformer settings are nested under the "transformer" section.
        config = config["transformer"].copy()

        # Resource-conscious settings for CPU training.
        config["batch_size"] = 2
        config["max_length"] = 160
        config["gradient_accumulation_steps"] = 4
        config["max_train_samples_cpu"] = args.max_train_samples
        config["epochs"] = args.epochs
        config["random_state"] = 42

    train_path, validation_path, vocabulary_path = (
        verify_training_data(config)
    )

    print("\nMODEL CONFIGURATION")
    print("-" * 45)
    print(f"Model: {config['model_name']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Maximum sequence length: {config['max_length']}")
    print(f"Training sample limit: {args.max_train_samples}")
    print(f"Epochs: {args.epochs}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    print("\nChecking tokenizer availability...")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"]
    )

    print(f"Tokenizer loaded: {tokenizer.__class__.__name__}")

    if args.check_only:
        print("\nSTAGE 1 CHECK PASSED")
        print("No model training was performed.")
        return

    print("\nStarting MiniLM training...")

    train_transformer(
        train_path=train_path,
        validation_path=validation_path,
        vocabulary_path=vocabulary_path,
        model_path=ROOT / "models/minilm_multilabel",
        output_dir=ROOT / "outputs",
        config=config,
        full_data=False,
        epochs_override=args.epochs,
    )

    print("\nTRANSFORMER TRAINING FINISHED")


if __name__ == "__main__":
    main()