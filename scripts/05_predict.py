"""
scripts/05_predict.py
======================
Inference CLI tool:
  1. Accepts an input CSV with an 'address' column
  2. Cleans addresses using TextCleaner
  3. Extracts embeddings + regex features
  4. Loads the trained HybridClassifier
  5. Outputs predictions + confidence scores to an output CSV

Usage:
    python scripts/05_predict.py \\
        --input  data/raw/new_addresses.csv \\
        --output predictions.csv \\
        [--config config.yaml]

Output CSV columns:
    address, predicted_label, confidence
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import TextCleaner
from src.features import EmbeddingExtractor, RegexFeatureExtractor, HybridFeatureStack
from src.models import HybridClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("05_predict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Address classification inference CLI"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file (must contain an 'address' column)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for output CSV with predictions",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--address-column",
        default=None,
        help="Override address column name from config",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip embedding cache and re-encode from scratch",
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
    prep_cfg = cfg["preprocessing"]
    emb_cfg = cfg["embeddings"]
    feat_cfg = cfg["features"]

    address_col = args.address_column or data_cfg["address_column"]
    model_path = Path(data_cfg["artifacts_dir"]) / "model.joblib"
    scaler_path = Path(data_cfg["artifacts_dir"]) / "scaler.pkl"

    # ------------------------------------------------------------------ #
    # 1. Load input data
    # ------------------------------------------------------------------ #
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    logger.info("Loading input data from: %s", input_path)
    df = pd.read_csv(input_path)
    logger.info("Loaded %d rows.", len(df))

    if address_col not in df.columns:
        raise ValueError(
            f"Column '{address_col}' not found in input CSV. "
            f"Available columns: {list(df.columns)}"
        )

    # Keep original addresses for output
    original_addresses = df[address_col].tolist()

    # ------------------------------------------------------------------ #
    # 2. Clean addresses
    # ------------------------------------------------------------------ #
    logger.info("Cleaning addresses …")
    cleaner = TextCleaner(
        lowercase=prep_cfg.get("lowercase", True),
        remove_punctuation=prep_cfg.get("remove_punctuation", True),
        expand_abbreviations=prep_cfg.get("expand_abbreviations", True),
        normalize_ordinals=prep_cfg.get("normalize_ordinals", True),
        strip_extra_whitespace=prep_cfg.get("strip_extra_whitespace", True),
    )
    texts = cleaner.clean_series(df[address_col].fillna("").tolist())
    logger.info("Address cleaning complete.")

    # ------------------------------------------------------------------ #
    # 3. Extract features
    # ------------------------------------------------------------------ #
    # Embeddings
    logger.info("Extracting embeddings …")
    cache_dir = None if args.no_cache else emb_cfg["cache_dir"]
    emb_extractor = EmbeddingExtractor(
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        cache_dir=cache_dir or "artifacts/embeddings_cache",
        device=emb_cfg.get("device", "cpu"),
    )
    if args.no_cache and emb_extractor.cache_dir.exists():
        logger.info("Clearing embedding cache as requested …")
        emb_extractor.clear_cache()
    embeddings = emb_extractor.encode(texts, show_progress=True)
    logger.info("Embeddings shape: %s", embeddings.shape)

    # Regex features
    logger.info("Extracting regex features …")
    regex_extractor = RegexFeatureExtractor()
    regex_feats = regex_extractor.transform(texts)
    logger.info("Regex features shape: %s", regex_feats.shape)

    # Feature fusion (load pre-fitted scaler)
    logger.info("Fusing features …")
    stacker = HybridFeatureStack(
        scale_regex=feat_cfg.get("scale_regex", True),
        embedding_dim=embeddings.shape[1],
        regex_dim=regex_feats.shape[1],
    )
    if scaler_path.exists():
        stacker.load_scaler(scaler_path)
        X = stacker.transform(embeddings, regex_feats)
    else:
        logger.warning(
            "Scaler not found at %s — using unscaled regex features.", scaler_path
        )
        X = stacker.fit_transform(embeddings, regex_feats)

    logger.info("Final feature matrix shape: %s", X.shape)

    # ------------------------------------------------------------------ #
    # 4. Load model and predict
    # ------------------------------------------------------------------ #
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run 03_train.py first."
        )
    logger.info("Loading model from: %s", model_path)
    classifier = HybridClassifier.load(model_path)

    logger.info("Running inference on %d samples …", len(X))
    predictions, confidences = classifier.predict_with_confidence(X)

    # ------------------------------------------------------------------ #
    # 5. Build and save output CSV
    # ------------------------------------------------------------------ #
    output_df = pd.DataFrame(
        {
            address_col: original_addresses,
            "predicted_label": predictions,
            "confidence": np.round(confidences, 4),
        }
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    logger.info("Predictions saved to: %s", output_path)
    logger.info("=" * 60)
    logger.info("Prediction summary:")
    logger.info(output_df["predicted_label"].value_counts().to_string())
    logger.info(
        "Mean confidence: %.4f | Min: %.4f | Max: %.4f",
        confidences.mean(), confidences.min(), confidences.max(),
    )
    logger.info("Pipeline 05_predict completed successfully.")


if __name__ == "__main__":
    main()
