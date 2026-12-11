import argparse
from pathlib import Path

import yaml

from arxiv_classifier.data.prepare import prepare_dataset


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(ROOT / "data/raw/arxiv_metadata.csv"),
    )
    args = parser.parse_args()

    with open(ROOT / "config/config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    summary, splits, label_counts = prepare_dataset(
        config=config,
        input_path=args.input,
        processed_dir=ROOT / "data/processed",
        output_dir=ROOT / "outputs",
    )

    print("\nDATA PREPARATION COMPLETE")
    print("=" * 45)
    print(f"Usable papers: {summary['papers_with_selected_labels']}")
    print(f"Selected labels: {summary['number_of_labels']}")
    print(f"Average labels per paper: {summary['average_labels_per_paper']:.3f}")

    print("\nSPLIT SIZES")
    for name, count in splits.items():
        print(f"{name}: {count}")

    print("\nLABEL DISTRIBUTION")
    print(label_counts.to_string(index=False))


if __name__ == "__main__":
    main()