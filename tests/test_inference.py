import json

import numpy as np
import pandas as pd
import pytest

from arxiv_classifier.inference import (
    build_paper_text,
    load_inference_artifacts,
    predict_papers,
)


def test_build_paper_text():
    text = build_paper_text(
        "Deep Learning",
        "A study of neural networks.",
    )

    assert text == (
        "Deep Learning. Deep Learning. A study of neural networks."
    )


def test_build_paper_text_rejects_empty_input():
    with pytest.raises(ValueError):
        build_paper_text("", "")


def test_load_inference_artifacts(tmp_path):
    labels = ["cs.AI", "cs.CV"]
    thresholds = {
        "global_threshold": 0.5,
        "per_label_thresholds": {
            "cs.AI": 0.4,
            "cs.CV": 0.6,
        },
        "validation_micro_f1_at_global_threshold": 0.7,
        "minimum_support_for_individual_threshold": 30,
        "labels": labels,
    }

    labels_path = tmp_path / "data" / "processed"
    labels_path.mkdir(parents=True)

    metrics_path = tmp_path / "outputs" / "metrics"
    metrics_path.mkdir(parents=True)

    (labels_path / "label_vocabulary.json").write_text(
        json.dumps(labels), encoding="utf-8"
    )
    (metrics_path / "classical_optimized_thresholds.json").write_text(
        json.dumps(thresholds), encoding="utf-8"
    )

    loaded_labels, loaded_thresholds = load_inference_artifacts(
        tmp_path, "classical"
    )

    assert loaded_labels == labels
    assert loaded_thresholds["global_threshold"] == 0.5


def test_load_inference_artifacts_rejects_mismatched_labels(tmp_path):
    labels_path = tmp_path / "data" / "processed"
    labels_path.mkdir(parents=True)

    metrics_path = tmp_path / "outputs" / "metrics"
    metrics_path.mkdir(parents=True)

    (labels_path / "label_vocabulary.json").write_text(
        json.dumps(["cs.AI"]), encoding="utf-8"
    )
    (metrics_path / "classical_optimized_thresholds.json").write_text(
        json.dumps({"labels": ["cs.CV"]}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="do not match"):
        load_inference_artifacts(tmp_path, "classical")


def test_predict_papers_classical_output(monkeypatch, tmp_path):
    labels = ["cs.AI", "cs.CV"]
    thresholds = {
        "global_threshold": 0.5,
        "per_label_thresholds": {
            "cs.AI": 0.4,
            "cs.CV": 0.6,
        },
        "validation_micro_f1_at_global_threshold": 0.7,
        "minimum_support_for_individual_threshold": 30,
        "labels": labels,
    }

    labels_path = tmp_path / "data" / "processed"
    labels_path.mkdir(parents=True)

    metrics_path = tmp_path / "outputs" / "metrics"
    metrics_path.mkdir(parents=True)

    model_path = tmp_path / "models"
    model_path.mkdir()

    (labels_path / "label_vocabulary.json").write_text(
        json.dumps(labels), encoding="utf-8"
    )
    (metrics_path / "classical_optimized_thresholds.json").write_text(
        json.dumps(thresholds), encoding="utf-8"
    )
    (model_path / "tfidf_logistic_regression.joblib").touch()

    import arxiv_classifier.inference as inference

    
    monkeypatch.setattr(
        inference,
        "predict_classical",
        lambda model_path, texts: (
            np.array([[0.8, 0.3]]),
            labels,
        ),
    )

    papers = pd.DataFrame([{
        "title": "A paper about artificial intelligence",
        "abstract": "A short abstract.",
    }])

    result = predict_papers(
        papers=papers,
        model_type="classical",
        root=tmp_path,
        config={},
    )

    assert result.loc[0, "predicted_labels"] == "cs.AI"
    assert result.loc[0, "predicted_label_count"] == 1
    assert result.loc[0, "probability_cs.AI"] == pytest.approx(0.8)
    assert result.loc[0, "probability_cs.CV"] == pytest.approx(0.3)


def test_predict_papers_rejects_missing_columns(tmp_path):
    papers = pd.DataFrame([{"title": "A paper"}])

    with pytest.raises(ValueError, match="missing required columns"):
        predict_papers(
            papers=papers,
            model_type="classical",
            root=tmp_path,
            config={},
        )