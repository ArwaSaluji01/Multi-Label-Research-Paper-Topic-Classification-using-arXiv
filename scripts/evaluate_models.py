from pathlib import Path

import yaml

from arxiv_classifier.evaluation.analysis import run_evaluation


ROOT = Path(__file__).resolve().parents[1]


def main():
    with open(
        ROOT / "config/config.yaml",
        encoding="utf-8",
    ) as f:
        project_config = yaml.safe_load(f)

    run_evaluation(
        root=ROOT,
        transformer_config=project_config["transformer"],
    )


if __name__ == "__main__":
    main()