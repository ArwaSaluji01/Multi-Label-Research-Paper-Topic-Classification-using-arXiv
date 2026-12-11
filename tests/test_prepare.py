import numpy as np
import pandas as pd
import pytest

from arxiv_classifier.data.prepare import (
    parse_categories,
    clean_text,
    encode_labels,
    split_dataset,
)


def test_parse_categories():
    assert parse_categories("cs.AI cs.CV cs.LG") == [
        "cs.AI", "cs.CV", "cs.LG"
    ]


def test_parse_empty_categories():
    assert parse_categories(None) == []


def test_clean_text():
    assert clean_text("  Neural   Networks \n for NLP ") == (
        "Neural Networks for NLP"
    )


def test_encode_labels():
    df = pd.DataFrame({
        "categories_list": [
            ["cs.AI", "cs.CV"],
            ["cs.CV"],
            ["cs.AI"],
        ]
    })

    result = encode_labels(df, ["cs.AI", "cs.CV"])

    expected = np.array([
        [1, 1],
        [0, 1],
        [1, 0],
    ])

    np.testing.assert_array_equal(result, expected)


def test_split_sizes_and_no_overlap():
    df = pd.DataFrame({"id": range(100)})
    labels = np.zeros((100, 2), dtype=int)
    labels[:50, 0] = 1
    labels[50:, 1] = 1

    train, validation, test = split_dataset(
        df, labels, 0.8, 0.1, 0.1, 42
    )

    assert len(train) + len(validation) + len(test) == 100

    ids = [
        set(train["id"]),
        set(validation["id"]),
        set(test["id"]),
    ]

    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])


def test_invalid_split_sizes():
    df = pd.DataFrame({"id": range(10)})
    labels = np.ones((10, 2), dtype=int)

    with pytest.raises(ValueError):
        split_dataset(df, labels, 0.7, 0.2, 0.2, 42)