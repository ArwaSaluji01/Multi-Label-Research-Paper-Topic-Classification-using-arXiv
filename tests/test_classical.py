import numpy as np
import pandas as pd
import pytest

from arxiv_classifier.models.classical import (
    encode_labels,
    build_baseline_model,
    calculate_metrics,
)


def test_encode_labels():
    labels = ["cs.AI", "cs.CV", "cs.LG"]
    series = pd.Series(["cs.AI cs.CV", "cs.LG", "cs.AI"])

    result = encode_labels(series, labels)

    expected = np.array([
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
    ])

    np.testing.assert_array_equal(result, expected)


def test_encode_labels_rejects_unknown_label():
    with pytest.raises(ValueError):
        encode_labels(
            pd.Series(["cs.AI cs.UNKNOWN"]),
            ["cs.AI", "cs.CV"],
        )


def test_model_pipeline_structure():
    model = build_baseline_model()

    assert "tfidf" in model.named_steps
    assert "classifier" in model.named_steps


def test_metric_calculation():
    y_true = np.array([
        [1, 1, 0],
        [0, 1, 0],
        [1, 0, 1],
    ])

    y_pred = np.array([
        [1, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
    ])

    metrics, per_label = calculate_metrics(
        y_true,
        y_pred,
        ["cs.AI", "cs.CV", "cs.LG"],
    )

    assert metrics["micro_f1"] > 0
    assert 0 <= metrics["hamming_loss"] <= 1
    assert len(per_label) == 3