from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "outputs" / "metrics"
PREDICTIONS = ROOT / "outputs" / "predictions"
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "docs" / "assets"

ASSETS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# VISUAL DESIGN
# --------------------------------------------------

BG = "#f5e2d7"
ORANGE = "#ce6f39"
SLATE = "#80889d"
NAVY = "#2c395c"
WHITE = "#fff9f5"
GRID = "#dfc9bd"
MUTED = "#766d70"

CLASSICAL = ORANGE
TRANSFORMER = SLATE

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "axes.titleweight": "bold",
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": BG,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing artifact: {path}\n"
            "Run the project evaluation pipeline first."
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing artifact: {path}\n"
            "Run the project evaluation pipeline first."
        )

    return pd.read_csv(path)


def load_project_data():

    labels = load_json(
        PROCESSED / "label_vocabulary.json"
    )

    classical_metrics = load_json(
        METRICS / "classical_test_metrics.json"
    )

    transformer_metrics = load_json(
        METRICS / "transformer_test_metrics.json"
    )

    classical_per_label = load_csv(
        METRICS / "classical_test_per_label_metrics.csv"
    )

    transformer_per_label = load_csv(
        METRICS / "transformer_test_per_label_metrics.csv"
    )

    classical_thresholds = load_json(
        METRICS / "classical_optimized_thresholds.json"
    )

    transformer_thresholds = load_json(
        METRICS / "transformer_optimized_thresholds.json"
    )

    classical_errors = load_csv(
        PREDICTIONS / "classical_test_errors.csv"
    )

    transformer_errors = load_csv(
        PREDICTIONS / "transformer_test_errors.csv"
    )

    return {
        "labels": labels,
        "classical_metrics": classical_metrics,
        "transformer_metrics": transformer_metrics,
        "classical_per_label": classical_per_label,
        "transformer_per_label": transformer_per_label,
        "classical_thresholds": classical_thresholds,
        "transformer_thresholds": transformer_thresholds,
        "classical_errors": classical_errors,
        "transformer_errors": transformer_errors,
    }


# --------------------------------------------------
# SHARED HELPERS
# --------------------------------------------------

def finish_plot(fig, filename):

    fig.savefig(
        ASSETS / filename,
        dpi=260,
        bbox_inches="tight",
        pad_inches=0.3,
    )

    plt.close(fig)

    print(f"Generated: docs/assets/{filename}")


def style_axis(ax):

    ax.set_facecolor(BG)

    ax.grid(
        axis="x",
        color=GRID,
        linewidth=0.8,
        alpha=0.65,
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)


def add_footer(fig, text):

    fig.text(
        0.09,
        0.035,
        text,
        fontsize=8,
        color=MUTED,
    )


def add_heading(fig, title, subtitle):

    fig.text(
        0.09,
        0.93,
        title,
        fontsize=21,
        fontweight="bold",
        color=NAVY,
    )

    fig.text(
        0.09,
        0.875,
        subtitle,
        fontsize=10,
        color=MUTED,
    )


# --------------------------------------------------
# 01. OVERALL MODEL COMPARISON
# --------------------------------------------------

def plot_model_comparison(data):

    classical = data["classical_metrics"]
    transformer = data["transformer_metrics"]

    metrics = [
        ("Micro-F1", "micro_f1"),
        ("Macro-F1", "macro_f1"),
        ("Weighted-F1", "weighted_f1"),
        ("Precision", "micro_precision"),
        ("Recall", "micro_recall"),
    ]

    names = [item[0] for item in metrics]

    c_values = [classical[item[1]] for item in metrics]
    t_values = [transformer[item[1]] for item in metrics]

    fig, ax = plt.subplots(figsize=(12, 7))

    fig.subplots_adjust(
        top=0.79,
        bottom=0.17,
        left=0.13,
        right=0.96,
    )

    add_heading(
        fig,
        "Two Models. Two Very Different Behaviors.",
        "Held-out test performance | Higher is better",
    )

    x = np.arange(len(names))
    width = 0.34

    bars1 = ax.bar(
        x - width / 2,
        c_values,
        width,
        color=CLASSICAL,
        label="TF-IDF + Logistic Regression",
        zorder=3,
    )

    bars2 = ax.bar(
        x + width / 2,
        t_values,
        width,
        color=TRANSFORMER,
        label="MiniLM",
        zorder=3,
    )

    for bars in [bars1, bars2]:

        for bar in bars:

            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.018,
                f"{value:.2f}",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=NAVY,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names)

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")

    style_axis(ax)

    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=9,
    )

    add_footer(
        fig,
        "MiniLM was trained on a limited subset for one epoch; "
        "this is a resource-constrained experiment.",
    )

    finish_plot(fig, "model_performance_comparison.png")


# --------------------------------------------------
# 02. PER-LABEL PERFORMANCE
# --------------------------------------------------

def plot_per_label_performance(data):

    classical = data["classical_per_label"].copy()
    transformer = data["transformer_per_label"].copy()

    merged = classical[
        ["label", "f1_score"]
    ].merge(
        transformer[["label", "f1_score"]],
        on="label",
        suffixes=("_classical", "_transformer"),
    )

    merged = merged.sort_values(
        "f1_score_classical",
        ascending=True,
    )

    y = np.arange(len(merged))

    fig, ax = plt.subplots(figsize=(12, 7.5))

    fig.subplots_adjust(
        top=0.79,
        bottom=0.13,
        left=0.17,
        right=0.96,
    )

    add_heading(
        fig,
        "Not Every Research Area Is Equally Difficult.",
        "Per-label F1 on the held-out test set",
    )

    for i, row in enumerate(merged.itertuples()):

        c = row.f1_score_classical
        t = row.f1_score_transformer

        ax.plot(
            [c, t],
            [i, i],
            color=GRID,
            linewidth=2,
            zorder=1,
        )

        ax.scatter(
            c,
            i,
            s=115,
            color=CLASSICAL,
            edgecolor=BG,
            linewidth=1.5,
            zorder=3,
        )

        ax.scatter(
            t,
            i,
            s=115,
            color=TRANSFORMER,
            edgecolor=BG,
            linewidth=1.5,
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(merged["label"])

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 score")

    style_axis(ax)

    handles = [
        plt.Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=CLASSICAL,
            markersize=9,
            label="TF-IDF + Logistic Regression",
        ),
        plt.Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=TRANSFORMER,
            markersize=9,
            label="MiniLM",
        ),
    ]

    ax.legend(
        handles=handles,
        frameon=False,
        loc="lower right",
    )

    add_footer(
        fig,
        "Each row represents one of the 10 selected arXiv categories.",
    )

    finish_plot(fig, "per_label_f1_comparison.png")


# --------------------------------------------------
# 03. PRECISION-RECALL LANDSCAPE
# --------------------------------------------------

def plot_precision_recall(data):

    fig, ax = plt.subplots(figsize=(10, 8))

    fig.subplots_adjust(
        top=0.80,
        bottom=0.15,
        left=0.12,
        right=0.96,
    )

    add_heading(
        fig,
        "Precision vs. Recall.",
        "Each point represents one research category",
    )

    models = [
        (
            data["classical_per_label"],
            CLASSICAL,
            "TF-IDF + Logistic Regression",
        ),
        (
            data["transformer_per_label"],
            TRANSFORMER,
            "MiniLM",
        ),
    ]

    for df, color, name in models:

        ax.scatter(
            df["precision"],
            df["recall"],
            s=90,
            color=color,
            edgecolors=BG,
            linewidths=1.5,
            alpha=0.95,
            label=name,
            zorder=3,
        )

        for row in df.itertuples():

            ax.annotate(
                row.label,
                (row.precision, row.recall),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                color=NAVY,
            )

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)

    ax.set_xlabel("Precision")
    ax.set_ylabel("Recall")

    ax.axline(
        (0, 0),
        (1, 1),
        color=GRID,
        linestyle="--",
        linewidth=1,
        zorder=0,
    )

    style_axis(ax)

    ax.legend(
        frameon=False,
        loc="lower left",
    )

    add_footer(
        fig,
        "Higher precision means fewer false positives; "
        "higher recall means fewer missed relevant labels.",
    )

    finish_plot(fig, "precision_recall_landscape.png")


# --------------------------------------------------
# 04. ERROR ANALYSIS
# --------------------------------------------------

def plot_error_analysis(data):

    def error_counts(df):

        if df.empty:
            return pd.DataFrame(
                columns=["label", "false_positive", "false_negative"]
            )

        counts = pd.crosstab(
            df["label"],
            df["error_type"],
        )

        for col in ["false_positive", "false_negative"]:
            if col not in counts.columns:
                counts[col] = 0

        return counts.reset_index()

    classical = error_counts(data["classical_errors"])
    transformer = error_counts(data["transformer_errors"])

    merged = classical.merge(
        transformer,
        on="label",
        suffixes=("_classical", "_transformer"),
        how="outer",
    ).fillna(0)

    merged["total"] = (
        merged["false_positive_classical"]
        + merged["false_negative_classical"]
    )

    merged = merged.sort_values("total", ascending=True)

    y = np.arange(len(merged))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 7),
        sharey=True,
    )

    fig.subplots_adjust(
        top=0.79,
        bottom=0.16,
        left=0.12,
        right=0.97,
        wspace=0.28,
    )

    add_heading(
        fig,
        "Where Do the Models Get It Wrong?",
        "False-positive and false-negative counts by category",
    )

    for ax, suffix, title, color in [
        (
            axes[0],
            "classical",
            "TF-IDF + Logistic Regression",
            CLASSICAL,
        ),
        (
            axes[1],
            "transformer",
            "MiniLM",
            SLATE,
        ),
    ]:

        fp = merged[f"false_positive_{suffix}"]
        fn = merged[f"false_negative_{suffix}"]

        ax.barh(
            y,
            fp,
            color=color,
            alpha=0.95,
            label="False positives",
        )

        ax.barh(
            y,
            fn,
            left=fp,
            color=NAVY,
            alpha=0.85,
            label="False negatives",
        )

        ax.set_title(
            title,
            fontsize=11,
            color=NAVY,
            pad=15,
        )

        ax.set_xlabel("Number of errors")

        style_axis(ax)

        ax.legend(
            frameon=False,
            fontsize=8,
            loc="lower right",
        )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(merged["label"])

    add_footer(
        fig,
        "Errors are counted per paper-label decision; "
        "one paper can contribute multiple errors.",
    )

    finish_plot(fig, "classification_error_analysis.png")


# --------------------------------------------------
# 05. LABEL CO-OCCURRENCE HEATMAP
# --------------------------------------------------

def plot_label_cooccurrence(data):

    labels = data["labels"]

    frames = []

    for name in ["train", "validation", "test"]:

        path = PROCESSED / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing processed dataset: {path}"
            )

        frames.append(
            pd.read_csv(path, usecols=["labels"])
        )

    df = pd.concat(frames, ignore_index=True)

    matrix = np.zeros(
        (len(df), len(labels)),
        dtype=np.int32,
    )

    label_to_index = {
        label: i
        for i, label in enumerate(labels)
    }

    for row_idx, value in enumerate(df["labels"].fillna("")):

        for label in str(value).split():

            if label in label_to_index:
                matrix[row_idx, label_to_index[label]] = 1

    # Jaccard similarity:
    # shared papers / papers containing either label.

    intersection = matrix.T @ matrix

    frequencies = matrix.sum(axis=0)

    union = (
        frequencies[:, None]
        + frequencies[None, :]
        - intersection
    )

    similarity = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=float),
        where=union != 0,
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    fig.subplots_adjust(
        top=0.80,
        bottom=0.17,
        left=0.18,
        right=0.90,
    )

    add_heading(
        fig,
        "Research Areas Rarely Exist in Isolation.",
        "Category co-occurrence measured using Jaccard similarity",
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "research_palette",
        [BG, "#d9a17f", ORANGE, NAVY],
    )

    image = ax.imshow(
        similarity,
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="equal",
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):

            value = similarity[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=WHITE if value > 0.45 else NAVY,
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.045,
        pad=0.04,
    )

    colorbar.set_label(
        "Jaccard similarity",
        color=NAVY,
    )

    add_footer(
        fig,
        "Jaccard(A, B) = papers containing both / papers containing either.",
    )

    finish_plot(fig, "label_cooccurrence_heatmap.png")


# --------------------------------------------------
# 06. LABEL CARDINALITY
# --------------------------------------------------

def plot_label_cardinality():

    frames = []

    for name in ["train", "validation", "test"]:

        frames.append(
            load_csv(PROCESSED / f"{name}.csv")
        )

    df = pd.concat(frames, ignore_index=True)

    cardinality = (
        df["labels"]
        .fillna("")
        .astype(str)
        .str.split()
        .apply(lambda x: len([label for label in x if label]))
    )

    counts = cardinality.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 7))

    fig.subplots_adjust(
        top=0.80,
        bottom=0.17,
        left=0.13,
        right=0.95,
    )

    add_heading(
        fig,
        "How Many Research Areas Does One Paper Cover?",
        "Distribution of selected labels per paper",
    )

    bars = ax.bar(
        counts.index,
        counts.values,
        width=0.65,
        color=ORANGE,
        edgecolor=BG,
        linewidth=1.5,
        zorder=3,
    )

    for bar in bars:

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.015,
            f"{int(bar.get_height()):,}",
            ha="center",
            fontsize=9,
            color=NAVY,
            fontweight="bold",
        )

    ax.set_xticks(counts.index)
    ax.set_xlabel("Number of labels assigned to a paper")
    ax.set_ylabel("Number of papers")

    style_axis(ax)

    average = cardinality.mean()

    ax.axvline(
        average,
        color=NAVY,
        linestyle="--",
        linewidth=1.8,
        label=f"Mean = {average:.2f} labels",
    )

    ax.legend(
        frameon=False,
        loc="upper right",
    )

    add_footer(
        fig,
        f"Total papers: {len(df):,} | "
        "Calculated from all three processed splits.",
    )

    finish_plot(fig, "label_cardinality_distribution.png")


# --------------------------------------------------
# 07. OPTIMIZED THRESHOLD PROFILE
# --------------------------------------------------

def plot_thresholds(data):

    def extract_thresholds(artifact):

        thresholds = artifact["per_label_thresholds"]

        if isinstance(thresholds, list):
            return dict(zip(data["labels"], thresholds))

        return thresholds

    classical = extract_thresholds(
        data["classical_thresholds"]
    )

    transformer = extract_thresholds(
        data["transformer_thresholds"]
    )

    labels = data["labels"]

    fig, ax = plt.subplots(figsize=(11, 7))

    fig.subplots_adjust(
        top=0.80,
        bottom=0.17,
        left=0.13,
        right=0.96,
    )

    add_heading(
        fig,
        "One Threshold Does Not Fit Every Category.",
        "Decision thresholds optimized on validation predictions",
    )

    x = np.arange(len(labels))
    width = 0.34

    c_values = [classical[label] for label in labels]
    t_values = [transformer[label] for label in labels]

    ax.bar(
        x - width / 2,
        c_values,
        width,
        color=CLASSICAL,
        label="TF-IDF + Logistic Regression",
        zorder=3,
    )

    ax.bar(
        x + width / 2,
        t_values,
        width,
        color=TRANSFORMER,
        label="MiniLM",
        zorder=3,
    )

    ax.axhline(
        0.5,
        color=NAVY,
        linestyle="--",
        linewidth=1.3,
        label="Default threshold (0.50)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Optimized decision threshold")

    style_axis(ax)

    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=8,
    )

    add_footer(
        fig,
        "Thresholds are selected using validation data, "
        "not the held-out test set.",
    )

    finish_plot(fig, "optimized_threshold_comparison.png")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GENERATING ARXIV PROJECT VISUALIZATIONS")
    print("=" * 60)

    data = load_project_data()

    plots = [
        (
            "Model comparison",
            lambda: plot_model_comparison(data),
        ),
        (
            "Per-label performance",
            lambda: plot_per_label_performance(data),
        ),
        (
            "Precision-recall landscape",
            lambda: plot_precision_recall(data),
        ),
        (
            "Classification errors",
            lambda: plot_error_analysis(data),
        ),
        (
            "Label co-occurrence",
            lambda: plot_label_cooccurrence(data),
        ),
        (
            "Label cardinality",
            plot_label_cardinality,
        ),
        (
            "Optimized thresholds",
            lambda: plot_thresholds(data),
        ),
    ]

    for name, function in plots:

        print(f"\nGenerating: {name}")

        function()

    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print(f"Output directory: {ASSETS}")
    print("=" * 60)


if __name__ == "__main__":
    main()