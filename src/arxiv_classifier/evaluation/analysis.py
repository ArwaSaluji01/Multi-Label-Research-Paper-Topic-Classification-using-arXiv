import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score, precision_recall_fscore_support

from transformers import AutoTokenizer

from arxiv_classifier.models.classical import (
    encode_labels,
    calculate_metrics,
)

from arxiv_classifier.models.transformer import (
    MiniLMForMultiLabelClassification,
    make_loader,
    evaluate_model,
)


def optimize_thresholds(
    y_true,
    probabilities,
    min_support=30,
):
    """
    Optimize per-label thresholds using validation predictions.
    Rare labels use a shared global threshold.
    """

    candidates = np.arange(0.10, 0.91, 0.02)

    best_global_threshold = 0.5
    best_global_f1 = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(np.int8)
        score = f1_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0,
        )

        if score > best_global_f1:
            best_global_f1 = score
            best_global_threshold = float(threshold)

    thresholds = []

    for label_idx in range(y_true.shape[1]):
        support = int(y_true[:, label_idx].sum())

        if support < min_support:
            thresholds.append(best_global_threshold)
            continue

        best_threshold = best_global_threshold
        best_score = -1.0

        for threshold in candidates:
            predictions = (
                probabilities[:, label_idx] >= threshold
            ).astype(np.int8)

            score = f1_score(
                y_true[:, label_idx],
                predictions,
                zero_division=0,
            )

            if score > best_score:
                best_score = score
                best_threshold = float(threshold)

        thresholds.append(best_threshold)

    return {
        "global_threshold": best_global_threshold,
        "per_label_thresholds": thresholds,
        "validation_micro_f1_at_global_threshold": best_global_f1,
        "minimum_support_for_individual_threshold": min_support,
    }


def predictions_from_thresholds(probabilities, thresholds):
    """Convert probabilities into binary predictions using label thresholds."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    thresholds = np.asarray(thresholds, dtype=np.float32)

    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a 2D array.")

    if thresholds.ndim == 0:
        pass
    elif thresholds.ndim != 1 or thresholds.shape[0] != probabilities.shape[1]:
        raise ValueError(
            "Threshold count must match the number of labels."
        )

    return (probabilities >= thresholds).astype(np.int8)


def calculate_probability_metrics(
    y_true,
    probabilities,
    labels,
    thresholds,
):
    predictions = predictions_from_thresholds(
        probabilities,
        thresholds,
    )

    metrics, per_label = calculate_metrics(
        y_true,
        predictions,
        labels,
    )

    return metrics, per_label, predictions


def predict_classical(model_path, texts):
    artifact = joblib.load(model_path)
    model = artifact["model"]

    probabilities = model.predict_proba(texts)

    return np.asarray(probabilities), artifact["labels"]


def predict_transformer(
    model_path,
    texts,
    labels,
    config,
    device,
):
    model_path = Path(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    checkpoint = torch.load(
        model_path / "classifier_head.pt",
        map_location=device,
        weights_only=True,
    )

    model = MiniLMForMultiLabelClassification(
        model_name=str(model_path),
        num_labels=len(labels),
        dropout=checkpoint["dropout"],
    )

    model.classifier.load_state_dict(
        checkpoint["classifier_state_dict"]
    )

    model.to(device)
    model.eval()

    text_df = pd.DataFrame({
        "text": texts,
    })

    dummy_labels = np.zeros(
        (len(text_df), len(labels)),
        dtype=np.int8,
    )

    loader = make_loader(
        text_df,
        dummy_labels,
        tokenizer,
        config,
        shuffle=False,
    )

    all_probabilities = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            logits = model(input_ids, attention_mask)

            all_probabilities.append(
                torch.sigmoid(logits).cpu().numpy()
            )

    return np.vstack(all_probabilities), model


def create_error_analysis(
    df,
    y_true,
    y_pred,
    probabilities,
    labels,
    output_path,
):
    records = []

    for label_idx, label in enumerate(labels):
        false_positive_indices = np.where(
            (y_true[:, label_idx] == 0)
            & (y_pred[:, label_idx] == 1)
        )[0]

        false_negative_indices = np.where(
            (y_true[:, label_idx] == 1)
            & (y_pred[:, label_idx] == 0)
        )[0]

        for index in false_positive_indices:
            records.append({
                "id": df.iloc[index]["id"],
                "label": label,
                "error_type": "false_positive",
                "probability": float(probabilities[index, label_idx]),
                "title": df.iloc[index]["title"],
                "true_labels": df.iloc[index]["labels"],
            })

        for index in false_negative_indices:
            records.append({
                "id": df.iloc[index]["id"],
                "label": label,
                "error_type": "false_negative",
                "probability": float(probabilities[index, label_idx]),
                "title": df.iloc[index]["title"],
                "true_labels": df.iloc[index]["labels"],
            })

    errors = pd.DataFrame(records)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    errors.to_csv(output_path, index=False)

    return errors


def evaluate_one_model(
    name,
    validation_df,
    test_df,
    validation_probabilities,
    test_probabilities,
    labels,
    output_dir,
):
    y_validation = encode_labels(
        validation_df["labels"], labels
    )
    y_test = encode_labels(
        test_df["labels"], labels
    )

    optimized = optimize_thresholds(
        y_validation,
        validation_probabilities,
    )

    thresholds = optimized["per_label_thresholds"]

    validation_metrics, _, _ = calculate_probability_metrics(
        y_validation,
        validation_probabilities,
        labels,
        thresholds,
    )

    test_metrics, test_per_label, test_predictions = (
        calculate_probability_metrics(
            y_test,
            test_probabilities,
            labels,
            thresholds,
        )
    )

    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

        
    threshold_artifact = {
        **optimized,
        "per_label_thresholds": {
            label: float(threshold)
            for label, threshold in zip(
                labels,
                optimized["per_label_thresholds"],
            )
        },
        "labels": labels,
    }

    with open(
        metrics_dir / f"{name}_optimized_thresholds.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(threshold_artifact, f, indent=4)

    with open(
        metrics_dir / f"{name}_optimized_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(validation_metrics, f, indent=4)

    with open(
        metrics_dir / f"{name}_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(test_metrics, f, indent=4)

    test_per_label.to_csv(
        metrics_dir / f"{name}_test_per_label_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({
        "id": test_df["id"],
        "true_labels": test_df["labels"],
        "predicted_labels": [
            " ".join(
                label
                for label, value in zip(labels, row)
                if value
            )
            for row in test_predictions
        ],
    })

    prediction_df.to_csv(
        predictions_dir / f"{name}_test_predictions.csv",
        index=False,
    )

    errors = create_error_analysis(
        test_df,
        y_test,
        test_predictions,
        test_probabilities,
        labels,
        predictions_dir / f"{name}_test_errors.csv",
    )

    print(f"\n{name.upper()} — OPTIMIZED TEST RESULTS")
    print("-" * 45)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nPer-label metrics:")
    print(test_per_label.to_string(index=False))

    print("\nError counts:")
    if len(errors):
        print(errors["error_type"].value_counts().to_string())
    else:
        print("No classification errors.")

    return test_metrics, test_per_label


def run_evaluation(
    root,
    transformer_config,
):
    root = Path(root)

    validation_df = pd.read_csv(
        root / "data/processed/validation.csv"
    )
    test_df = pd.read_csv(
        root / "data/processed/test.csv"
    )

    with open(
        root / "data/processed/label_vocabulary.json",
        encoding="utf-8",
    ) as f:
        labels = json.load(f)

    # Classical model probabilities.
    classical_validation, classical_labels = predict_classical(
        root / "models/tfidf_logistic_regression.joblib",
        validation_df["text"].fillna("").astype(str),
    )

    classical_test, _ = predict_classical(
        root / "models/tfidf_logistic_regression.joblib",
        test_df["text"].fillna("").astype(str),
    )

    if classical_labels != labels:
        raise ValueError("Classical model label vocabulary mismatch.")

    # Transformer model probabilities.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cpu":
        torch.set_num_threads(4)

    transformer_validation, _ = predict_transformer(
        root / "models/minilm_multilabel",
        validation_df["text"].fillna("").astype(str).tolist(),
        labels,
        transformer_config,
        device,
    )

    transformer_test, _ = predict_transformer(
        root / "models/minilm_multilabel",
        test_df["text"].fillna("").astype(str).tolist(),
        labels,
        transformer_config,
        device,
    )

    results = {}

    for name, validation_probs, test_probs in [
        (
            "classical",
            classical_validation,
            classical_test,
        ),
        (
            "transformer",
            transformer_validation,
            transformer_test,
        ),
    ]:
        metrics, per_label = evaluate_one_model(
            name,
            validation_df,
            test_df,
            validation_probs,
            test_probs,
            labels,
            root / "outputs",
        )

        results[name] = metrics

    comparison = pd.DataFrame(results).T
    comparison.index.name = "model"

    comparison.to_csv(
        root / "outputs/metrics/model_comparison.csv"
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 55)
    print(comparison.to_string())

    return comparison