import numpy as np

from arxiv_classifier.evaluation.analysis import (
    optimize_thresholds,
    predictions_from_thresholds,
)


def test_threshold_optimization_returns_valid_thresholds():
    y_true = np.array([
        [1, 0],
        [1, 1],
        [0, 1],
        [0, 1],
        [1, 0],
        [0, 0],
    ])

    probabilities = np.array([
        [0.9, 0.2],
        [0.8, 0.8],
        [0.2, 0.9],
        [0.1, 0.7],
        [0.7, 0.2],
        [0.1, 0.1],
    ])

    result = optimize_thresholds(
        y_true,
        probabilities,
        min_support=2,
    )

    assert len(result["per_label_thresholds"]) == 2

    assert all(
        0.1 <= value <= 0.9
        for value in result["per_label_thresholds"]
    )


def test_rare_labels_use_global_threshold():
    y_true = np.array([
        [1, 0],
        [1, 0],
        [1, 0],
        [0, 0],
    ])

    probabilities = np.array([
        [0.9, 0.3],
        [0.8, 0.2],
        [0.7, 0.4],
        [0.1, 0.1],
    ])

    result = optimize_thresholds(
        y_true,
        probabilities,
        min_support=2,
    )

    assert (
        result["per_label_thresholds"][1]
        == result["global_threshold"]
    )


def test_predictions_from_thresholds():
    probabilities = np.array([
        [0.8, 0.3],
        [0.4, 0.9],
    ])

    thresholds = [0.5, 0.5]

    predictions = predictions_from_thresholds(
        probabilities,
        thresholds,
    )

    expected = np.array([
        [1, 0],
        [0, 1],
    ])

    np.testing.assert_array_equal(predictions, expected)