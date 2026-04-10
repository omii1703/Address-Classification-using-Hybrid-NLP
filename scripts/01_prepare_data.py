"""
scripts/01_prepare_data.py
===========================
Data preparation pipeline:
  1. Load raw CSV
  2. Clean / normalize addresses (TextCleaner)
  3. Augment minority classes (SyntheticDataGenerator)
  4. Save processed data to data/processed/

Usage:
    python scripts/01_prepare_data.py [--config config.yaml]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

# Ensure src is importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import TextCleaner, SyntheticDataGenerator

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("01_prepare_data")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Data preparation pipeline")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to config.yaml"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    aug_cfg = cfg["augmentation"]

    train_file = data_cfg["train_file"]
    processed_dir = Path(data_cfg["processed_dir"])
    label_col = data_cfg["label_column"]
    text_col = data_cfg["address_column"]

    # ------------------------------------------------------------------ #
    # 1. Load raw data
    # ------------------------------------------------------------------ #
    logger.info("Loading training data from: %s", train_file)
    if not os.path.exists(train_file):
        raise FileNotFoundError(
            f"Training file not found: {train_file}\n"
            "Please place your raw CSV in data/raw/train.csv"
        )

    df = pd.read_csv(train_file)
    logger.info("Loaded %d rows, %d columns.", len(df), len(df.columns))

    # Handle column name mismatches - rename if needed
    if text_col not in df.columns and 'property_address' in df.columns:
        logger.info(f"Renaming 'property_address' to '{text_col}'")
        df = df.rename(columns={'property_address': text_col})
    
    if label_col not in df.columns and 'categories' in df.columns:
        logger.info(f"Renaming 'categories' to '{label_col}'")
        df = df.rename(columns={'categories': label_col})

    for col in [text_col, label_col]:
        if col not in df.columns:
            raise ValueError(
                f"Expected column '{col}' not found in CSV. "
                f"Available columns: {list(df.columns)}"
            )

    # Drop rows with missing address or label
    before = len(df)
    df = df.dropna(subset=[text_col, label_col])
    dropped = before - len(df)
    if dropped > 0:
        logger.warning("Dropped %d rows with null values.", dropped)

    logger.info("Class distribution (raw):\n%s", df[label_col].value_counts().to_string())

    # ------------------------------------------------------------------ #
    # 2. Clean addresses
    # ------------------------------------------------------------------ #
    logger.info("Cleaning address text …")
    cleaner = TextCleaner(
        lowercase=prep_cfg.get("lowercase", True),
        remove_punctuation=prep_cfg.get("remove_punctuation", True),
        expand_abbreviations=prep_cfg.get("expand_abbreviations", True),
        normalize_ordinals=prep_cfg.get("normalize_ordinals", True),
        strip_extra_whitespace=prep_cfg.get("strip_extra_whitespace", True),
    )
    df[text_col] = cleaner.clean_series(df[text_col])
    logger.info("Address cleaning complete.")

    # ------------------------------------------------------------------ #
    # 3. Augment minority classes
    # ------------------------------------------------------------------ #
    if aug_cfg.get("enabled", True):
        logger.info("Running synthetic data augmentation …")
        generator = SyntheticDataGenerator(
            minority_classes=aug_cfg["minority_classes"],
            target_ratio=aug_cfg["target_ratio"],
            max_augment_per_sample=aug_cfg["max_augment_per_sample"],
            seed=aug_cfg["seed"],
        )
        df = generator.generate(df, label_col=label_col, text_col=text_col)
        logger.info(
            "Post-augmentation class distribution:\n%s",
            df[label_col].value_counts().to_string(),
        )
    else:
        logger.info("Augmentation disabled — skipping.")

    # ------------------------------------------------------------------ #
    # 4. Save processed data
    # ------------------------------------------------------------------ #
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "train_cleaned.csv"
    df.to_csv(output_path, index=False)
    logger.info("Processed data saved to: %s", output_path)
    logger.info("Total samples: %d", len(df))
    logger.info("Pipeline 01_prepare_data completed successfully.")


if __name__ == "__main__":
    main()