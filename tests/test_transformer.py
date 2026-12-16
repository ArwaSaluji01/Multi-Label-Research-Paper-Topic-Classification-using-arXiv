import numpy as np
import pandas as pd
import torch

from arxiv_classifier.models.transformer import (
    select_training_subset,
    calculate_pos_weights,
)


def test_select_training_subset():
    df = pd.DataFrame({"id": range(100)})

    labels = np.zeros((100, 2), dtype=np.int8)
    labels[:50, 0] = 1
    labels[50:, 1] = 1

    subset, subset_labels = select_training_subset(
        df,
        labels,
        maximum=40,
        random_state=42,
    )

    assert len(subset) == 40
    assert subset["id"].nunique() == 40
    assert subset_labels.shape == (40, 2)
    assert np.all(subset_labels.sum(axis=0) > 0)


def test_select_training_subset_keeps_all_if_below_limit():
    df = pd.DataFrame({"id": range(10)})
    labels = np.ones((10, 2), dtype=np.int8)

    subset, subset_labels = select_training_subset(
        df,
        labels,
        maximum=20,
        random_state=42,
    )

    assert len(subset) == 10
    np.testing.assert_array_equal(labels, subset_labels)


def test_calculate_pos_weights():
    labels = np.array([
        [1, 0],
        [1, 0],
        [0, 1],
        [1, 0],
    ])

    weights = calculate_pos_weights(
        labels,
        torch.device("cpu"),
    )

    assert weights.shape == (2,)
    assert torch.all(weights >= 1)
    assert torch.all(weights <= 5)
