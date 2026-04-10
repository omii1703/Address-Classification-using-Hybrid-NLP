# Address Classification — Hybrid ML Pipeline

A production-grade address classification system using a hybrid feature stack (semantic embeddings + structural regex patterns) with a LightGBM + Logistic Regression ensemble.

---

## Architecture Overview

```
Raw CSV Data
     │
     ▼
01_prepare_data.py
  ├── TextCleaner      → normalize addresses (abbreviations, ordinals, punctuation)
  └── SyntheticDataGenerator → augment minority classes (landparcel, others)
     │
     ▼
02_build_features.py
  ├── EmbeddingExtractor   → all-mpnet-base-v2 (768-dim, disk-cached)
  ├── RegexFeatureExtractor → 15 regex patterns + statistical features (20-dim)
  └── HybridFeatureStack   → fuse embeddings + scaled regex → final matrix
     │
     ▼
03_train.py
  └── HybridClassifier  → LightGBM (60%) + LogisticRegression (40%) soft voting
     │
     ▼
04_evaluate.py
  └── calculate_metrics() → accuracy, macro F1, weighted F1 + reports/plots
     │
     ▼
05_predict.py  (CLI inference)
  └── outputs predictions + confidence scores to CSV
```

---

## Installation

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Prepare Data
```bash
python scripts/01_prepare_data.py
```
- Reads `data/raw/train.csv`
- Cleans and normalizes addresses
- Augments minority classes (`landparcel`, `others`)
- Saves to `data/processed/train_cleaned.csv`

### Step 2 — Build Features
```bash
python scripts/02_build_features.py
```
- Generates 768-dim sentence embeddings (cached in `artifacts/embeddings_cache/`)
- Extracts 20-dim regex/structural features
- Fuses into a single feature matrix
- Saves to `data/processed/features.npz`

### Step 3 — Train
```bash
python scripts/03_train.py
```
- Loads feature matrix
- Trains LightGBM + Logistic Regression ensemble
- Saves model artifact to `artifacts/model.joblib`

### Step 4 — Evaluate
```bash
python scripts/04_evaluate.py
```
- Loads model and test features
- Outputs accuracy, macro F1, weighted F1
- Saves confusion matrix and classification report to `artifacts/evaluation/`

### Step 5 — Predict (Inference)
```bash
python scripts/05_predict.py --input data/raw/new_addresses.csv --output predictions.csv
```
- Accepts a CSV with an `address` column
- Outputs predictions + confidence scores

---

## Project Structure

```
.
├── config.yaml
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
│   ├── embeddings_cache/
│   └── evaluation/
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── text_cleaner.py
│   │   └── augmentor.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   ├── regex_features.py
│   │   └── feature_stack.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── classifier.py
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_build_features.py
│   ├── 03_train.py
│   ├── 04_evaluate.py
│   └── 05_predict.py
└── tests/
    └── test_features.py
```

---

## Classes & Labels

| Label | Description |
|-------|-------------|
| `flat` | Residential flat/apartment addresses |
| `landparcel` | Land/plot addresses *(minority class)* |
| `commercial` | Commercial property addresses |
| `others` | Miscellaneous *(minority class)* |

---

## Configuration

All hyperparameters and paths are controlled via `config.yaml`. Key sections:

| Section | Purpose |
|---------|---------|
| `data` | Raw/processed file paths |
| `model.lightgbm` | LightGBM hyperparameters |
| `model.logistic_regression` | LR hyperparameters |
| `model.ensemble` | Voting weights |
| `embeddings` | Model name, batch size, cache dir |
| `augmentation` | Minority class augmentation settings |

---

## Running Tests

```bash
pytest tests/ -v
```
