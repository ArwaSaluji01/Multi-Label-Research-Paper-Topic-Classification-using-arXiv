import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


def parse_categories(value):
    if pd.isna(value):
        return []
    return sorted(set(str(value).split()))


def clean_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_and_clean_data(input_path):
    df = pd.read_csv(input_path)

    required = {
        "id", "title", "abstract", "categories",
        "primary_category", "published"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    initial_rows = len(df)

    duplicate_count = int(df["id"].duplicated().sum())
    missing_titles = int(df["title"].isna().sum())
    missing_abstracts = int(df["abstract"].isna().sum())

    df = df.drop_duplicates(subset="id").copy()
    df["title"] = df["title"].apply(clean_text)
    df["abstract"] = df["abstract"].apply(clean_text)
    df["categories_list"] = df["categories"].apply(parse_categories)

    df = df[
        (df["title"].str.len() > 0)
        & (df["abstract"].str.len() > 0)
        & (df["categories_list"].str.len() > 0)
    ].copy()

    report = {
        "initial_rows": int(initial_rows),
        "rows_after_cleaning": int(len(df)),
        "duplicate_ids_removed": duplicate_count,
        "missing_titles_in_source": missing_titles,
        "missing_abstracts_in_source": missing_abstracts,
    }

    return df.reset_index(drop=True), report


def select_labels(df, selected_categories, min_frequency):
    category_counts = (
        df["categories_list"]
        .explode()
        .value_counts()
        .rename_axis("category")
        .reset_index(name="paper_count")
    )

    selected_counts = category_counts[
        category_counts["category"].isin(selected_categories)
    ].copy()

    retained_labels = sorted(
        selected_counts.loc[
            selected_counts["paper_count"] >= min_frequency,
            "category"
        ].tolist()
    )

    if len(retained_labels) < 2:
        raise ValueError(
            "Fewer than two labels meet the minimum frequency. "
            "Lower min_label_frequency or inspect category counts."
        )

    selected_counts["selected"] = (
        selected_counts["category"].isin(retained_labels)
    )

    return retained_labels, category_counts, selected_counts


def encode_labels(df, labels):
    label_matrix = np.zeros((len(df), len(labels)), dtype=np.int8)

    for row_idx, categories in enumerate(df["categories_list"]):
        for col_idx, label in enumerate(labels):
            if label in categories:
                label_matrix[row_idx, col_idx] = 1

    return label_matrix


def split_dataset(df, label_matrix, train_size, validation_size,
                  test_size, random_state):
    total = train_size + validation_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError("Train, validation and test sizes must sum to 1.")

    indices = np.arange(len(df))

    first_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=(validation_size + test_size),
        random_state=random_state,
    )

    train_idx, remaining_idx = next(
        first_split.split(indices, label_matrix)
    )

    remaining_labels = label_matrix[remaining_idx]
    relative_test_size = test_size / (validation_size + test_size)

    second_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=relative_test_size,
        random_state=random_state + 1,
    )

    relative_validation_idx, relative_test_idx = next(
        second_split.split(remaining_idx, remaining_labels)
    )

    # Map subset-relative indices back to original dataframe indices.
    validation_idx = remaining_idx[relative_validation_idx]
    test_idx = remaining_idx[relative_test_idx]

    return (
        df.iloc[train_idx].copy(),
        df.iloc[validation_idx].copy(),
        df.iloc[test_idx].copy(),
    )


def build_model_text(df, title_weight=2, abstract_weight=1):
    return (
        ((df["title"] + " ") * title_weight)
        + ((df["abstract"] + " ") * abstract_weight)
    ).str.strip()


def save_eda(df, labels, label_matrix, category_counts,
             selected_counts, quality_report, output_dir):
    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    label_counts = pd.DataFrame({
        "label": labels,
        "paper_count": label_matrix.sum(axis=0),
    }).sort_values("paper_count", ascending=False)

    cardinality = label_matrix.sum(axis=1)

    summary = {
        **quality_report,
        "number_of_labels": int(len(labels)),
        "papers_with_selected_labels": int(len(df)),
        "single_label_papers": int((cardinality == 1).sum()),
        "multi_label_papers": int((cardinality > 1).sum()),
        "average_labels_per_paper": float(cardinality.mean()),
        "median_labels_per_paper": float(np.median(cardinality)),
        "maximum_labels_per_paper": int(cardinality.max()),
        "selected_labels": labels,
    }

    with open(metrics_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    category_counts.to_csv(
        metrics_dir / "category_distribution.csv", index=False
    )
    selected_counts.to_csv(
        metrics_dir / "selected_category_distribution.csv", index=False
    )
    label_counts.to_csv(
        metrics_dir / "label_distribution.csv", index=False
    )

    # Category frequency chart
    top_categories = category_counts.head(20).sort_values("paper_count")

    plt.figure(figsize=(10, 7))
    plt.barh(top_categories["category"], top_categories["paper_count"])
    plt.xlabel("Number of papers")
    plt.ylabel("arXiv category")
    plt.title("Top 20 arXiv Categories")
    plt.tight_layout()
    plt.savefig(plots_dir / "category_distribution.png", dpi=200)
    plt.close()

    # Selected label frequency chart
    plt.figure(figsize=(10, 6))
    plt.bar(label_counts["label"], label_counts["paper_count"])
    plt.xlabel("Label")
    plt.ylabel("Number of papers")
    plt.title("Selected Label Distribution")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "label_distribution.png", dpi=200)
    plt.close()

    # Labels per paper
    plt.figure(figsize=(8, 5))
    bins = np.arange(0.5, cardinality.max() + 1.5, 1)
    plt.hist(cardinality, bins=bins, edgecolor="black")
    plt.xlabel("Number of selected labels per paper")
    plt.ylabel("Number of papers")
    plt.title("Label Cardinality Distribution")
    plt.xticks(range(1, int(cardinality.max()) + 1))
    plt.tight_layout()
    plt.savefig(plots_dir / "label_cardinality.png", dpi=200)
    plt.close()

    return summary, label_counts


def prepare_dataset(config, input_path, processed_dir, output_dir):
    df, quality_report = load_and_clean_data(input_path)

    preprocessing = config["preprocessing"]
    labels, category_counts, selected_counts = select_labels(
        df,
        preprocessing["selected_categories"],
        preprocessing["min_label_frequency"],
    )

    label_matrix = encode_labels(df, labels)

    # Keep papers that have at least one selected label.
    valid_rows = label_matrix.sum(axis=1) > 0
    df = df.loc[valid_rows].reset_index(drop=True)
    label_matrix = label_matrix[valid_rows]

    df["labels"] = [
        " ".join(label for label, value in zip(labels, row) if value)
        for row in label_matrix
    ]

    df["text"] = build_model_text(
        df,
        preprocessing["text"]["title_weight"],
        preprocessing["text"]["abstract_weight"],
    )

    train_df, validation_df, test_df = split_dataset(
        df,
        label_matrix,
        preprocessing["train_size"],
        preprocessing["validation_size"],
        preprocessing["test_size"],
        preprocessing["random_state"],
    )

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "id", "title", "abstract", "text", "categories",
        "primary_category", "labels", "published"
    ]

    for name, split in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:
        split[output_columns].to_csv(
            processed_dir / f"{name}.csv", index=False
        )

    summary, label_counts = save_eda(
        df,
        labels,
        label_matrix,
        category_counts,
        selected_counts,
        quality_report,
        output_dir,
    )

    # Save the exact label vocabulary for future inference.
    with open(processed_dir / "label_vocabulary.json", "w") as f:
        json.dump(labels, f, indent=4)

    split_summary = {
        "train": len(train_df),
        "validation": len(validation_df),
        "test": len(test_df),
        "total": len(df),
    }

    with open(
        Path(output_dir) / "metrics" / "split_summary.json", "w"
    ) as f:
        json.dump(split_summary, f, indent=4)

    return summary, split_summary, label_counts