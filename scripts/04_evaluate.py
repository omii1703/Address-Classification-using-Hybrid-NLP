"""
scripts/04_evaluate.py
=======================
Evaluation pipeline:
  1. Load trained model from artifacts/model.joblib
  2. Load validation CSV (val.csv)
  3. Build features using SAME pipeline as training
  4. Compute metrics (accuracy, macro F1, weighted F1)
  5. Generate classification report + confusion matrix

Usage:
    python scripts/04_evaluate.py --val-file data/raw/val.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import HybridClassifier
from src.evaluation import calculate_metrics
from src.features.build_features import build_features  # IMPORTANT
from src.preprocessing.text_cleaner import TextCleaner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("04_evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation pipeline")

    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config file"
    )

    parser.add_argument(
        "--val-file",
        default="data/raw/val.csv",
        help="Path to validation CSV file"
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------ #
    # Load config
    # ------------------------------------------------------------------ #
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]

    artifacts_dir = Path(data_cfg["artifacts_dir"])
    model_path = artifacts_dir / "model.joblib"
    output_dir = eval_cfg.get("output_dir", "artifacts/evaluation")

    # ------------------------------------------------------------------ #
    # 1. Load trained model
    # ------------------------------------------------------------------ #
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run 03_train.py first."
        )

    logger.info("Loading model from: %s", model_path)
    classifier = HybridClassifier.load(model_path)

    # ------------------------------------------------------------------ #
    # 2. Load validation CSV
    # ------------------------------------------------------------------ #
    val_path = Path(args.val_file)

    if not val_path.exists():
        raise FileNotFoundError(f"{val_path} not found")

    logger.info("Loading validation data from: %s", val_path)

    df = pd.read_csv(val_path)

    address_col = data_cfg["address_column"]
    label_col = data_cfg["label_column"]
    
    # Fallback to val.csv specific columns if standard ones don't exist
    if address_col not in df.columns and "property_address" in df.columns:
        address_col = "property_address"
    if label_col not in df.columns and "categories" in df.columns:
        label_col = "categories"

    texts = [str(x) for x in df[address_col].fillna("")]
    
    logger.info("Cleaning validation data...")
    cleaner = TextCleaner(**cfg.get("preprocessing", {}))
    texts = cleaner.clean_series(texts)
    
    y_test = np.array([str(val) if pd.notna(val) else "others" for val in df[label_col]])

    logger.info("Validation samples: %d", len(texts))

    # ------------------------------------------------------------------ #
    # 3. Build features (same pipeline as training)
    # ------------------------------------------------------------------ #
    logger.info("Building features for validation data...")

    X_test = build_features(texts, fit=False)

    # ------------------------------------------------------------------ #
    # 4. Generate predictions
    # ------------------------------------------------------------------ #
    logger.info("Generating predictions...")
    y_pred = classifier.predict(X_test)
    y_pred = np.array([str(val) for val in y_pred])

    # ------------------------------------------------------------------ #
    # 5. Compute metrics
    # ------------------------------------------------------------------ #
    logger.info("Computing evaluation metrics...")

    metrics = calculate_metrics(
        y_test,
        y_pred,
        labels=list(classifier.classes_) if classifier.classes_ is not None else None,
        output_dir=output_dir,
        verbose=True,
    )

    # ------------------------------------------------------------------ #
    # 6. Confusion matrix
    # ------------------------------------------------------------------ #
    if eval_cfg.get("plot_confusion_matrix", True):
        try:
            classifier._plot_confusion_matrix(
                y_test,
                y_pred,
                output_dir=output_dir
            )
        except Exception as exc:
            logger.warning("Could not generate confusion matrix: %s", exc)

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    logger.info("-" * 60)
    logger.info("FINAL EVALUATION SUMMARY")
    logger.info("-" * 60)
    logger.info("  Accuracy    : %.4f", metrics["accuracy"])
    logger.info("  Macro F1    : %.4f", metrics["macro_f1"])
    logger.info("  Weighted F1 : %.4f", metrics["weighted_f1"])
    logger.info("-" * 60)

    logger.info("Pipeline 04_evaluate completed successfully.")


if __name__ == "__main__":
    main()  