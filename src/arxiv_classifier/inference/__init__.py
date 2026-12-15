from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from arxiv_classifier.evaluation.analysis import (
    predict_classical,
    predict_transformer,
    predictions_from_thresholds,
)


def build_paper_text(title: str, abstract: str) -> str:
    """Combine and validate a paper's title and abstract."""
    title = str(title or "").strip()
    abstract = str(abstract or "").strip()

    if not title and not abstract:
        raise ValueError("At least a title or abstract must be provided.")

    return f"{title}. {title}. {abstract}".strip()


def load_inference_artifacts(root: Path, model_type: str):
    """Load label vocabulary and optimized thresholds."""
    if model_type not in {"classical", "transformer"}:
        raise ValueError("model_type must be 'classical' or 'transformer'.")

    labels_path = root / "data" / "processed" / "label_vocabulary.json"
    thresholds_path = (
        root / "outputs" / "metrics"
        / f"{model_type}_optimized_thresholds.json"
    )

    if not labels_path.exists():
        raise FileNotFoundError(f"Label vocabulary not found: {labels_path}")

    if not thresholds_path.exists():
        raise FileNotFoundError(f"Threshold file not found: {thresholds_path}")

    with labels_path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    with thresholds_path.open("r", encoding="utf-8") as file:
        thresholds = json.load(file)

    if not isinstance(labels, list) or not labels:
        raise ValueError("Label vocabulary must be a non-empty JSON list.")

    if thresholds.get("labels") != labels:
        raise ValueError("Threshold labels do not match the saved label vocabulary.")

    return labels, thresholds


def predict_papers(
    papers: pd.DataFrame,
    model_type: str,
    root: Path,
    config: dict,
) -> pd.DataFrame:
    """Predict arXiv categories for a dataframe containing title and abstract."""
    required_columns = {"title", "abstract"}
    missing = required_columns - set(papers.columns)

    if missing:
        raise ValueError(
            f"Input dataframe is missing required columns: {sorted(missing)}"
        )

    if papers.empty:
        raise ValueError("Input dataframe contains no papers.")

    result = papers.copy().reset_index(drop=True)

    texts = [
        build_paper_text(title, abstract)
        for title, abstract in zip(result["title"], result["abstract"])
    ]

    labels, threshold_data = load_inference_artifacts(root, model_type)
    per_label_thresholds = threshold_data["per_label_thresholds"]

    if not isinstance(per_label_thresholds, dict):
        raise ValueError("Per-label thresholds must be stored as a dictionary.")

    missing_thresholds = set(labels) - set(per_label_thresholds)

    if missing_thresholds:
        raise ValueError(
            f"Missing thresholds for labels: {sorted(missing_thresholds)}"
        )

    thresholds = np.array(
        [per_label_thresholds[label] for label in labels],
        dtype=np.float32,
    )

    if model_type == "classical":
        model_path = root / "models" / "tfidf_logistic_regression.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Classical model not found: {model_path}")

        probabilities, model_labels = predict_classical(model_path, texts)

        if model_labels != labels:
            raise ValueError("Classical model label vocabulary mismatch.")

    elif model_type == "transformer":
        model_path = root / "models" / "minilm_multilabel"

        if not model_path.exists():
            raise FileNotFoundError(f"Transformer model not found: {model_path}")

        import torch

        device = torch.device("cpu")

        probabilities, _ = predict_transformer(
            model_path=model_path,
            texts=texts,
            labels=labels,
            config=config,
            device=device,
        )

    else:
        raise ValueError("model_type must be 'classical' or 'transformer'.")

    probabilities = np.asarray(probabilities)

    expected_shape = (len(result), len(labels))

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Expected probability shape {expected_shape}, "
            f"received {probabilities.shape}."
        )

    predictions = predictions_from_thresholds(
        probabilities,
        thresholds,
    )

    result["predicted_labels"] = [
        ";".join(
            label
            for label, selected in zip(labels, row)
            if selected
        )
        for row in predictions
    ]

    result["predicted_label_count"] = predictions.sum(axis=1)

    for index, label in enumerate(labels):
        result[f"probability_{label}"] = probabilities[:, index]

    return result