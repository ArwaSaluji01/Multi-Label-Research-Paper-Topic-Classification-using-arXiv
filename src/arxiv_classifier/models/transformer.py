import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from iterstrat.ml_stratifiers import (
    MultilabelStratifiedShuffleSplit,
)

from arxiv_classifier.models.classical import (
    encode_labels,
    calculate_metrics,
)


class ArxivDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


class MultiLabelCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.padding_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            return_tensors="pt",
        )

    def __call__(self, features):
        labels = torch.stack([
            feature.pop("labels") for feature in features
        ])

        batch = self.padding_collator(features)
        batch["labels"] = labels

        return batch


class MiniLMForMultiLabelClassification(nn.Module):
    def __init__(self, model_name, num_labels, dropout=0.2):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled_output = outputs.last_hidden_state[:, 0]
        pooled_output = self.dropout(pooled_output)

        return self.classifier(pooled_output)


def select_training_subset(df, label_matrix, maximum, random_state):
    if maximum is None or len(df) <= maximum:
        return df.reset_index(drop=True), label_matrix

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=maximum / len(df),
        random_state=random_state,
    )

    _, selected_indices = next(
        splitter.split(np.zeros(len(df)), label_matrix)
    )

    selected_df = df.iloc[selected_indices].reset_index(drop=True)
    selected_labels = label_matrix[selected_indices]

    return selected_df, selected_labels


def make_loader(df, labels, tokenizer, config, shuffle):
    dataset = ArxivDataset(
        df["text"].fillna("").astype(str).tolist(),
        labels,
        tokenizer,
        config["max_length"],
    )

    collator = MultiLabelCollator(tokenizer)

    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def calculate_pos_weights(y_train, device):
    positives = y_train.sum(axis=0)
    negatives = len(y_train) - positives

    weights = np.sqrt(
        negatives / np.maximum(positives, 1)
    )

    weights = np.clip(weights, 1.0, 5.0)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


def evaluate_model(model, loader, device, threshold):
    model.eval()

    all_probabilities = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            logits = model(input_ids, attention_mask)

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )
            all_targets.append(
                batch["labels"].numpy()
            )

    probabilities = np.vstack(all_probabilities)
    targets = np.vstack(all_targets)

    predictions = (probabilities >= threshold).astype(np.int8)

    return targets, predictions, probabilities


def save_transformer_model(model, tokenizer, labels, model_path):
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)

    model.encoder.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)

    torch.save(
        {
            "classifier_state_dict": model.classifier.state_dict(),
            "dropout": model.dropout.p,
            "num_labels": len(labels),
        },
        model_path / "classifier_head.pt",
    )

    with open(
        model_path / "label_vocabulary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(labels, f, indent=4)


def train_transformer(
    train_path,
    validation_path,
    vocabulary_path,
    model_path,
    output_dir,
    config,
    full_data=False,
    epochs_override=None,
):
    torch.manual_seed(config["random_state"])
    np.random.seed(config["random_state"])

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        torch.set_num_threads(4)

    print(f"Training device: {device}")

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    with open(vocabulary_path, encoding="utf-8") as f:
        labels = json.load(f)

    y_train = encode_labels(train_df["labels"], labels)
    y_validation = encode_labels(validation_df["labels"], labels)

    maximum = (
        None if full_data or device.type == "cuda"
        else config["max_train_samples_cpu"]
    )

    train_df, y_train = select_training_subset(
        train_df,
        y_train,
        maximum,
        config["random_state"],
    )

    if np.any(y_train.sum(axis=0) == 0):
        raise ValueError(
            "Training subset does not contain every label. "
            "Increase max_train_samples_cpu."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"]
    )

    train_loader = make_loader(
        train_df, y_train, tokenizer, config, shuffle=True
    )

    validation_loader = make_loader(
        validation_df, y_validation, tokenizer, config, shuffle=False
    )

    model = MiniLMForMultiLabelClassification(
        model_name=config["model_name"],
        num_labels=len(labels),
        dropout=config["dropout"],
    ).to(device)

    pos_weights = calculate_pos_weights(y_train, device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    epochs = epochs_override or config["epochs"]
    accumulation = config["gradient_accumulation_steps"]

    steps_per_epoch = math.ceil(
        len(train_loader) / accumulation
    )

    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * 0.1)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    best_micro_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"Labels: {len(labels)}")
    print(f"Epochs: {epochs}")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, targets)

            total_loss += loss.item()

            (loss / accumulation).backward()

            is_accumulation_step = (
                (batch_idx + 1) % accumulation == 0
            )
            is_last_batch = (
                batch_idx + 1 == len(train_loader)
            )

            if is_accumulation_step or is_last_batch:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["max_gradient_norm"],
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        average_loss = total_loss / len(train_loader)

        targets, predictions, probabilities = evaluate_model(
            model,
            validation_loader,
            device,
            config["decision_threshold"],
        )

        metrics, per_label = calculate_metrics(
            targets,
            predictions,
            labels,
        )

        epoch_result = {
            "epoch": epoch + 1,
            "training_loss": average_loss,
            **metrics,
        }

        history.append(epoch_result)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Training loss: {average_loss:.4f}")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        if metrics["micro_f1"] > best_micro_f1:
            best_micro_f1 = metrics["micro_f1"]
            best_epoch = epoch + 1
            patience_counter = 0

            save_transformer_model(
                model, tokenizer, labels, model_path
            )

            with open(
                metrics_dir / "transformer_validation_metrics.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(metrics, f, indent=4)

            per_label.to_csv(
                metrics_dir / "transformer_per_label_metrics.csv",
                index=False,
            )

            prediction_df = pd.DataFrame({
                "id": validation_df["id"],
                "true_labels": validation_df["labels"],
                "predicted_labels": [
                    " ".join(
                        label
                        for label, value in zip(labels, row)
                        if value
                    )
                    for row in predictions
                ],
            })

            prediction_df.to_csv(
                predictions_dir / "transformer_validation_predictions.csv",
                index=False,
            )

        else:
            patience_counter += 1

        if patience_counter >= config["early_stopping_patience"]:
            print("Early stopping triggered.")
            break

    with open(
        metrics_dir / "transformer_training_history.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(history, f, indent=4)

    print("\nTRANSFORMER TRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation micro F1: {best_micro_f1:.4f}")
    print(f"Model saved to: {model_path}")

    return history