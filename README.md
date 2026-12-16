# Multi-Label Research Paper Topic Classification using arXiv

A machine learning project that predicts multiple research topics for an academic paper using its title and abstract. The project explores both traditional machine learning and transformer-based approaches, with a focus on reliable multi-label evaluation.

## Overview

Research papers often span multiple areas of computer science. Assigning a single category can overlook their interdisciplinary nature.

This project builds a multi-label text classification pipeline that predicts relevant arXiv computer science categories from research paper metadata.

Two approaches are implemented and evaluated:

- **Classical ML:** TF-IDF with One-vs-Rest Logistic Regression.
- **Deep Learning:** A MiniLM-based transformer with a custom multi-label classification head.

The models are evaluated on a held-out test set using micro-F1, macro-F1, weighted-F1, Hamming loss, subset accuracy, and per-label metrics.

## Key Features

- arXiv metadata collection through the official API.
- Text cleaning and preprocessing.
- Title-weighted text representation.
- Multi-label encoding across 10 computer science categories.
- Iterative multi-label stratified data splitting.
- TF-IDF feature extraction with unigram and bigram features.
- One-vs-Rest Logistic Regression baseline.
- MiniLM transformer-based classification.
- Validation-based global and per-label threshold optimization.
- Per-label performance evaluation.
- False-positive and false-negative analysis.
- Reusable prediction and inference pipeline.
- Unit tests for data processing, models, evaluation, and inference.
- Publication-ready model comparison and exploratory visualizations.
- Per-label precision-recall and error analysis.
- Label co-occurrence analysis using Jaccard similarity.
- Validation-based decision threshold visualization.

## Dataset

The project uses research paper metadata from arXiv, including:

- Paper ID
- Title
- Abstract
- Authors
- Categories
- Primary category
- Publication date

The processed dataset contains **16,757 papers** across 10 selected computer science categories.

### Selected categories

| Category | Research area |
|---|---|
| cs.AI | Artificial Intelligence |
| cs.CL | Computation and Language |
| cs.CV | Computer Vision |
| cs.DB | Databases |
| cs.DS | Data Structures and Algorithms |
| cs.IR | Information Retrieval |
| cs.LG | Machine Learning |
| cs.NE | Neural and Evolutionary Computing |
| cs.RO | Robotics |
| cs.SE | Software Engineering |

### Dataset split

| Split | Papers |
|---|---:|
| Training | 13,407 |
| Validation | 1,663 |
| Test | 1,687 |
| **Total** | **16,757** |

The dataset is split using iterative multi-label stratification to better preserve label distributions across the three subsets.

### Visualizations

The project includes visual analyses of dataset composition,
multi-label relationships, model performance, and classification errors.

All visualizations are generated using the project's evaluation
artifacts and processed datasets.

#### 1. Overall model performance

Comparison of TF-IDF + Logistic Regression and MiniLM across
precision, recall, micro-F1, macro-F1, and weighted-F1.

![Model Performance Comparison](docs/assets/model_performance_comparison.png)

#### 2. Per-label performance

Comparison of F1 scores across the ten selected arXiv categories.

![Per-label F1 Comparison](docs/assets/per_label_f1_comparison.png)

#### 3. Precision-recall analysis

Visualizes the precision-recall trade-off across individual
research categories for both models.

![Precision Recall Landscape](docs/assets/precision_recall_landscape.png)

#### 4. Classification error analysis

Compares false positives and false negatives across research
categories to reveal differences in model prediction behavior.

![Classification Error Analysis](docs/assets/classification_error_analysis.png)

#### 5. Research category co-occurrence

A Jaccard similarity heatmap showing relationships between
research categories that frequently appear together in papers.

![Label Co-occurrence Heatmap](docs/assets/label_cooccurrence_heatmap.png)

#### 6. Label cardinality distribution

Shows the number of selected research categories assigned
to individual papers.

![Label Cardinality](docs/assets/label_cardinality_distribution.png)

#### 7. Optimized decision thresholds

Compares validation-optimized decision thresholds across
the selected categories for both models.

![Optimized Thresholds](docs/assets/optimized_threshold_comparison.png)

## Methodology

### 1. Preprocessing

- Remove duplicate paper IDs.
- Normalize whitespace in titles and abstracts.
- Parse category assignments.
- Retain the selected categories that satisfy the minimum frequency requirement.
- Encode each paper using a multi-hot label vector.
- Give titles greater weight than abstracts when constructing model input.

The final text representation repeats the title twice and includes the abstract once.

### 2. Classical machine learning

The baseline uses:

- TF-IDF vectorization.
- Unigrams and bigrams.
- Maximum vocabulary size of 100,000 features.
- Sublinear term frequency scaling.
- One-vs-Rest classification.
- Logistic Regression as the binary classifier for each label.

This approach provides a computationally efficient baseline for comparison.

### 3. Transformer model

The deep learning experiment uses:

- Pretrained `nreimers/MiniLM-L6-H384-uncased`.
- A custom classification head.
- Sigmoid-based multi-label probability outputs.
- Binary cross-entropy with logits.
- Weighted loss for label imbalance.
- AdamW optimization.

The experiment was run under CPU and memory constraints using a 1,008-paper training subset for one epoch. Its results are therefore an experimental comparison, not a fully optimized transformer benchmark.

### 4. Threshold optimization

Rather than relying exclusively on a fixed 0.5 decision threshold, the project optimizes thresholds using validation predictions.

- A global threshold is selected using micro-F1.
- Individual thresholds are optimized for sufficiently supported labels.
- Rare labels use the global threshold.
- The selected thresholds are then applied to the held-out test predictions.

The test set is not used to select thresholds.

## Results

### Test set performance

| Metric | TF-IDF + Logistic Regression | MiniLM |
|---|---:|---:|
| Micro Precision | **0.6583** | 0.2069 |
| Micro Recall | 0.7873 | **0.9003** |
| Micro-F1 | **0.7171** | 0.3364 |
| Macro-F1 | **0.5994** | 0.2380 |
| Weighted-F1 | **0.7191** | 0.4226 |
| Hamming Loss | **0.0861** | 0.4920 |
| Subset Accuracy | **0.3918** | 0.0000 |

### Interpretation

The TF-IDF + Logistic Regression model achieved the strongest overall performance.

It outperformed MiniLM on micro-F1, macro-F1, weighted-F1, Hamming loss, and subset accuracy.

The transformer achieved higher recall but substantially lower precision, indicating that it generated too many positive label predictions.

This experiment demonstrates that a computationally efficient classical approach can outperform a resource-constrained transformer experiment on a multi-label text classification task.

The transformer results should be interpreted in the context of its limited training subset and single training epoch.

## Error Analysis

The evaluation pipeline exports false-positive and false-negative predictions for both models.

This makes it possible to inspect:

- Categories that are frequently over-predicted.
- Relevant categories that are missed.
- Differences in model behavior across labels.
- Potential effects of class imbalance and threshold selection.

## Project Structure

```text
arxiv-multilabel-classification/
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_baseline.py
│   ├── train_transformer.py
│   ├── evaluate_models.py
│   └── generate_visualizations.py
│
├── src/
│   └── arxiv_classifier/
│       ├── data/
│       │   ├── arxiv_api.py
│       │   └── prepare.py
│       ├── evaluation/
│       │   └── analysis.py
│       ├── inference/
│       │   └── __init__.py
│       └── models/
│           ├── classical.py
│           └── transformer.py
│
├── tests/
│
├── docs/
│   └── assets/
│       ├── model_performance_comparison.png
│       ├── per_label_f1_comparison.png
│       ├── precision_recall_landscape.png
│       ├── classification_error_analysis.png
│       ├── label_cooccurrence_heatmap.png
│       ├── label_cardinality_distribution.png
│       └── optimized_threshold_comparison.png
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ArwaSaluji01/Multi-Label-Research-Paper-Topic-Classification-using-arXiv.git

cd Multi-Label-Research-Paper-Topic-Classification-using-arXiv
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Place the raw arXiv metadata CSV at:

```text
data/raw/arxiv_metadata.csv
```

Prepare the dataset:

```bash
python -m scripts.prepare_data
```

Train the classical baseline:

```bash
python -m scripts.train_baseline
```

Train the transformer experiment:

```bash
python -m scripts.train_transformer --epochs 1 --max-train-samples 1000
```

Evaluate both models:

```bash
python -m scripts.evaluate_models
```

Run the test suite:

```bash
python -m pytest tests/ -v
```

Generate visualizations:

```bash
python -m scripts.generate_visualizations
```

**Note:** Trained models, raw data, processed datasets, and generated outputs are excluded from version control. Run the corresponding pipeline steps to regenerate them. The transformer training command above reproduces the resource-constrained experiment, not a full-data benchmark.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Iterative Stratification
- pytest
- arXiv API

## Future Improvements

- Train and evaluate the transformer on a larger training subset.
- Experiment with learning-rate schedules and training duration.
- Improve calibration and per-label threshold selection.
- Explore class imbalance handling and alternative loss functions.
- Add a lightweight interface for interactive paper classification.
- Expand the label taxonomy beyond the selected computer science categories.
