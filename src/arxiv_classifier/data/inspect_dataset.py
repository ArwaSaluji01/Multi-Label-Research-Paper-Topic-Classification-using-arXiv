import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from datasets import load_from_disk


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "arxiv_categories"
)

REPORT_DIR = PROJECT_ROOT / "outputs" / "metrics"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = (
    REPORT_DIR / "arxiv_categories_inspection.json"
)


REQUIRED_COLUMNS = {
    "id",
    "title",
    "abstract",
    "categories",
    "creation_date",
}


EXPECTED_SPLITS = {
    "train",
    "validation",
    "test",
}


def normalize_text(value):

    if value is None:
        return ""

    return " ".join(str(value).split()).strip().lower()


def text_hash(value):

    normalized = normalize_text(value)

    if not normalized:
        return None

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def normalize_categories(value):

    if value is None:
        return []

    if isinstance(value, str):

        value = [value]

    if not isinstance(value, (list, tuple, set)):

        return []

    labels = set()

    for category in value:

        if category is None:
            continue

        category = str(category).strip()

        if category:
            labels.add(category)

    return sorted(labels)


def inspect_dataset():

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            "Replacement dataset not found. "
            "Run dataset_loader.py first."
        )

    dataset = load_from_disk(
        str(DATASET_PATH)
    )

    report = {
        "dataset_path": str(DATASET_PATH),
        "splits": {},
        "overall": {},
        "split_integrity": {},
    }

    print("=" * 70)
    print("REPLACEMENT ARXIV DATASET INSPECTION")
    print("=" * 70)

    print("\nAvailable splits:")

    for split_name, split_data in dataset.items():

        print(
            f"{split_name}: {len(split_data):,}"
        )

    available_splits = set(dataset.keys())

    report["overall"]["expected_splits_present"] = (
        EXPECTED_SPLITS.issubset(available_splits)
    )

    # Global tracking for cross-split duplication.
    global_abstracts = {}
    global_ids = {}

    overall_labels = Counter()

    total_records = 0
    total_missing_abstracts = 0
    total_missing_categories = 0

    for split_name, split_data in dataset.items():

        print("\n" + "=" * 60)
        print(f"SPLIT: {split_name}")
        print("=" * 60)

        columns = split_data.column_names

        print(f"\nRecords: {len(split_data):,}")
        print(f"Columns: {columns}")

        print("\nFeature schema:")

        for column, feature in split_data.features.items():

            print(f"{column}: {feature}")

        missing_columns = (
            REQUIRED_COLUMNS - set(columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing required columns in {split_name}: "
                f"{missing_columns}"
            )

        print("\nSample records:")

        for index in range(min(3, len(split_data))):

            record = split_data[index].copy()

            abstract = record.get("abstract")

            if isinstance(abstract, str):

                record["abstract"] = (
                    abstract[:500] + "..."
                    if len(abstract) > 500
                    else abstract
                )

            print(f"\nRecord {index}:")
            print(record)

        # Statistics.
        label_counts = Counter()

        cardinality_counts = Counter()

        abstract_lengths = []

        missing_abstracts = 0
        missing_categories = 0
        missing_ids = 0
        missing_titles = 0

        invalid_category_records = 0

        seen_ids = set()
        seen_abstracts = set()

        duplicate_ids_within_split = 0
        duplicate_abstracts_within_split = 0

        duplicate_ids_across_splits = 0
        duplicate_abstracts_across_splits = 0

        # Iterate records rather than converting the entire
        # dataset into a Pandas DataFrame.
        for record in split_data:

            total_records += 1

            paper_id = record.get("id")

            title = record.get("title")

            abstract = record.get("abstract")

            raw_categories = record.get("categories")

            # ID checks.
            if paper_id is None or not str(paper_id).strip():

                missing_ids += 1

            else:

                paper_id = str(paper_id).strip()

                if paper_id in seen_ids:

                    duplicate_ids_within_split += 1

                else:

                    seen_ids.add(paper_id)

                if paper_id in global_ids:

                    if global_ids[paper_id] != split_name:

                        duplicate_ids_across_splits += 1

                else:

                    global_ids[paper_id] = split_name

            # Title checks.
            if title is None or not str(title).strip():

                missing_titles += 1

            # Abstract checks.
            normalized_abstract = normalize_text(abstract)

            if not normalized_abstract:

                missing_abstracts += 1
                total_missing_abstracts += 1

            else:

                abstract_lengths.append(
                    len(str(abstract).strip())
                )

                digest = text_hash(abstract)

                if digest in seen_abstracts:

                    duplicate_abstracts_within_split += 1

                else:

                    seen_abstracts.add(digest)

                if digest in global_abstracts:

                    if global_abstracts[digest] != split_name:

                        duplicate_abstracts_across_splits += 1

                else:

                    global_abstracts[digest] = split_name

            # Category checks.
            if raw_categories is None or (
                isinstance(raw_categories, (list, tuple, set))
                and len(raw_categories) == 0
            ):

                missing_categories += 1
                total_missing_categories += 1

                cardinality_counts[0] += 1

                continue

            if not isinstance(
                raw_categories,
                (list, tuple, set, str)
            ):

                invalid_category_records += 1

                continue

            labels = normalize_categories(
                raw_categories
            )

            if not labels:

                missing_categories += 1
                total_missing_categories += 1

                cardinality_counts[0] += 1

                continue

            cardinality_counts[len(labels)] += 1

            label_counts.update(labels)

            overall_labels.update(labels)

        valid_abstract_count = (
            len(split_data) - missing_abstracts
        )

        split_report = {

            "record_count": len(split_data),

            "columns": columns,

            "features": {
                column: str(feature)
                for column, feature in split_data.features.items()
            },

            "missing_ids": missing_ids,

            "missing_titles": missing_titles,

            "missing_abstracts": missing_abstracts,

            "missing_categories": missing_categories,

            "invalid_category_records": invalid_category_records,

            "valid_abstracts": valid_abstract_count,

            "unique_categories": len(label_counts),

            "category_frequencies": dict(
                label_counts.most_common()
            ),

            "top_20_categories": dict(
                label_counts.most_common(20)
            ),

            "rare_categories_1_to_10": {
                label: count
                for label, count in label_counts.items()
                if count <= 10
            },

            "rare_categories_1_to_50": {
                label: count
                for label, count in label_counts.items()
                if count <= 50
            },

            "rare_categories_1_to_100": {
                label: count
                for label, count in label_counts.items()
                if count <= 100
            },

            "label_cardinality_distribution": dict(
                sorted(cardinality_counts.items())
            ),

            "mean_labels_per_paper": (
                round(
                    sum(
                        count * cardinality
                        for cardinality, count
                        in cardinality_counts.items()
                    ) / len(split_data),
                    4
                )
                if len(split_data) else 0
            ),

            "max_labels_per_paper": (
                max(cardinality_counts)
                if cardinality_counts else 0
            ),

            "abstract_length_statistics": {

                "minimum": (
                    int(min(abstract_lengths))
                    if abstract_lengths else 0
                ),

                "maximum": (
                    int(max(abstract_lengths))
                    if abstract_lengths else 0
                ),

                "mean": (
                    round(float(np.mean(abstract_lengths)), 2)
                    if abstract_lengths else 0
                ),

                "median": (
                    round(float(np.median(abstract_lengths)), 2)
                    if abstract_lengths else 0
                ),
            },

            "duplicate_ids_within_split": (
                duplicate_ids_within_split
            ),

            "duplicate_abstracts_within_split": (
                duplicate_abstracts_within_split
            ),

            "duplicate_ids_across_splits": (
                duplicate_ids_across_splits
            ),

            "duplicate_abstracts_across_splits": (
                duplicate_abstracts_across_splits
            ),
        }

        report["splits"][split_name] = split_report

        print("\nCategory analysis:")

        print(
            f"Unique categories: {len(label_counts)}"
        )

        print("\nTop 20 categories:")

        for label, count in label_counts.most_common(20):

            print(f"{label}: {count}")

        print("\nLabel cardinality:")

        for count, frequency in sorted(
            cardinality_counts.items()
        ):

            print(
                f"{count} labels: {frequency:,} papers"
            )

        print("\nData quality:")

        print(f"Missing abstracts: {missing_abstracts}")

        print(f"Missing categories: {missing_categories}")

        print(
            "Duplicate abstracts within split: "
            f"{duplicate_abstracts_within_split}"
        )

        print(
            "Duplicate abstracts across splits: "
            f"{duplicate_abstracts_across_splits}"
        )

    # Overall report.
    report["overall"].update({

        "total_records": total_records,

        "total_missing_abstracts": total_missing_abstracts,

        "total_missing_categories": total_missing_categories,

        "total_unique_categories": len(overall_labels),

        "overall_category_frequencies": dict(
            overall_labels.most_common()
        ),

        "total_unique_ids": len(global_ids),

        "total_unique_abstracts": len(global_abstracts),

        "all_required_columns_present": all(
            REQUIRED_COLUMNS.issubset(
                set(split.column_names)
            )
            for split in dataset.values()
        ),
    })

    # Final split-integrity summary.
    report["split_integrity"] = {

        "expected_splits": sorted(EXPECTED_SPLITS),

        "available_splits": sorted(available_splits),

        "all_expected_splits_present": (
            EXPECTED_SPLITS.issubset(available_splits)
        ),

        "unique_ids_across_all_splits": len(global_ids),

        "unique_abstracts_across_all_splits": (
            len(global_abstracts)
        ),
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 70)

    print(f"\nReport saved: {REPORT_FILE}")

    print("\nOverall summary:")

    print(
        f"Total records: {total_records:,}"
    )

    print(
        f"Unique categories: {len(overall_labels)}"
    )

    print(
        f"Unique IDs: {len(global_ids)}"
    )

    print(
        f"Unique abstracts: {len(global_abstracts)}"
    )

    return report


if __name__ == "__main__":

    inspect_dataset()
