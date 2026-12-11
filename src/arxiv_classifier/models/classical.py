import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline


def encode_labels(label_series, label_vocabulary):
    label_to_index = {
        label: index
        for index, label in enumerate(label_vocabulary)
    }

    matrix = np.zeros(
        (len(label_series), len(label_vocabulary)),
        dtype=np.int8,
    )

    for row_idx, value in enumerate(label_series):
        labels = str(value).split()

        for label in labels:
            if label not in label_to_index:
                raise ValueError(f"Unknown label encountered: {label}")

            matrix[row_idx, label_to_index[label]] = 1

    return matrix


def build_baseline_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                max_features=100000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            OneVsRestClassifier(
                LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    solver="liblinear",
                    random_state=42,
                ),
                n_jobs=1,
            ),
        ),
    ])


def calculate_metrics(y_true, y_pred, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    per_label = pd.DataFrame({
        "label": labels,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support,
    })

    metrics = {
        "micro_precision": float(
            precision_recall_fscore_support(
                y_true, y_pred, average="micro", zero_division=0
            )[0]
        ),
        "micro_recall": float(
            precision_recall_fscore_support(
                y_true, y_pred, average="micro", zero_division=0
            )[1]
        ),
        "micro_f1": float(f1_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
    }

    return metrics, per_label


def train_and_evaluate(
    train_path,
    validation_path,
    vocabulary_path,
    model_path,
    output_dir,
):
    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    with open(vocabulary_path, encoding="utf-8") as f:
        labels = json.load(f)

    X_train = train_df["text"].fillna("").astype(str)
    X_validation = validation_df["text"].fillna("").astype(str)

    y_train = encode_labels(train_df["labels"], labels)
    y_validation = encode_labels(validation_df["labels"], labels)

    if np.any(y_train.sum(axis=0) == 0):
        raise ValueError("At least one label has no training examples.")

    model = build_baseline_model()

    print("Training TF-IDF + One-vs-Rest Logistic Regression...")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")
    print(f"Number of labels: {len(labels)}")

    model.fit(X_train, y_train)

    print("Generating validation predictions...")
    predictions = model.predict(X_validation)

    metrics, per_label = calculate_metrics(
        y_validation,
        predictions,
        labels,
    )

    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "model": model,
        "labels": labels,
    }, model_path)

    with open(
        metrics_dir / "baseline_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=4)

    per_label.to_csv(
        metrics_dir / "baseline_per_label_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({
        "id": validation_df["id"],
        "true_labels": validation_df["labels"],
        "predicted_labels": [
            " ".join(
                label for label, value in zip(labels, row) if value
            )
            for row in predictions
        ],
    })

    prediction_df.to_csv(
        predictions_dir / "baseline_validation_predictions.csv",
        index=False,
    )

    print("\nBASELINE VALIDATION RESULTS")
    print("=" * 45)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nPER-LABEL PERFORMANCE")
    print(per_label.to_string(index=False))

    print(f"\nModel saved to: {model_path}")

    return model, metrics, per_label