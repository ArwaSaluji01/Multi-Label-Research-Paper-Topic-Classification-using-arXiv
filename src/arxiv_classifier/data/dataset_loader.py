import json
from pathlib import Path
from datetime import datetime, timezone

from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi


DATASET_NAME = "TimSchopf/arxiv_categories"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_SAVE_DIR = RAW_DATA_DIR / "arxiv_categories"

CACHE_DIR = RAW_DATA_DIR / "cache_arxiv_categories"

METADATA_FILE = (
    RAW_DATA_DIR / "arxiv_categories_metadata.json"
)


def get_dataset_metadata():

    api = HfApi()

    info = api.dataset_info(DATASET_NAME)

    revision = info.sha

    metadata = {
        "dataset_name": DATASET_NAME,
        "dataset_id": info.id,
        "dataset_revision": revision,
        "retrieved_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "license": (
            info.card_data.get("license")
            if info.card_data
            else None
        ),
    }

    return metadata, revision


def load_arxiv_dataset():

    print("=" * 60)
    print("LOADING REPLACEMENT ARXIV DATASET")
    print("=" * 60)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    metadata, revision = get_dataset_metadata()

    print(f"\nDataset: {DATASET_NAME}")
    print(f"Revision: {revision}")

    if DATASET_SAVE_DIR.exists():

        print("\nExisting local dataset found.")

        dataset = load_from_disk(
            str(DATASET_SAVE_DIR)
        )

        print("Loading existing local copy.")

    else:

        dataset = load_dataset(
            DATASET_NAME,
            revision=revision,
            cache_dir=str(CACHE_DIR)
        )

        dataset.save_to_disk(
            str(DATASET_SAVE_DIR)
        )

        print("\nDataset downloaded and saved.")

    metadata["splits"] = {
        split_name: len(split_data)
        for split_name, split_data in dataset.items()
    }

    metadata["features"] = {
        split_name: {
            column: str(feature)
            for column, feature in split_data.features.items()
        }
        for split_name, split_data in dataset.items()
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nDataset splits:")

    for split_name, split_data in dataset.items():

        print(
            f"{split_name}: {len(split_data):,} records"
        )

    print(f"\nMetadata saved: {METADATA_FILE}")

    print(f"Dataset saved: {DATASET_SAVE_DIR}")

    return dataset


if __name__ == "__main__":

    arxiv_dataset = load_arxiv_dataset()