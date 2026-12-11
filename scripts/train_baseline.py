from pathlib import Path

from arxiv_classifier.models.classical import train_and_evaluate


ROOT = Path(__file__).resolve().parents[1]


def main():
    train_and_evaluate(
        train_path=ROOT / "data/processed/train.csv",
        validation_path=ROOT / "data/processed/validation.csv",
        vocabulary_path=ROOT / "data/processed/label_vocabulary.json",
        model_path=ROOT / "models/tfidf_logistic_regression.joblib",
        output_dir=ROOT / "outputs",
    )


if __name__ == "__main__":
    main()