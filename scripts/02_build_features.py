"""
scripts/02_build_features.py
Feature engineering with BGE-large (1024-dim) support.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.embeddings import EmbeddingExtractor
from src.features.regex_features import RegexFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("02_build_features")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--clear-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    emb_cfg = cfg["embeddings"]
    feat_cfg = cfg["features"]

    processed_dir = Path(data_cfg["processed_dir"])
    cleaned_path = processed_dir / "train_cleaned.csv"

    logger.info("Loading cleaned data from: %s", cleaned_path)
    df = pd.read_csv(cleaned_path)
    logger.info("Loaded %d samples.", len(df))

    texts = df[data_cfg["address_column"]].fillna("").tolist()
    labels = df[data_cfg["label_column"]].tolist()

    # Extract BGE embeddings (1024-dim)
    logger.info("Extracting BGE embeddings...")
    extractor = EmbeddingExtractor(
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        cache_dir=emb_cfg["cache_dir"],
        device=emb_cfg.get("device", "cpu"),
        normalize=emb_cfg.get("normalize", True),
        max_seq_length=emb_cfg.get("max_seq_length", 512),
    )
    
    if args.clear_cache:
        extractor.clear_cache()
    
    embeddings = extractor.encode(texts, show_progress=True)
    logger.info("Embeddings shape: %s (should be Nx1024 for BGE-large)", embeddings.shape)

    # Extract regex features (38-dim)
    logger.info("Extracting regex features...")
    regex_extractor = RegexFeatureExtractor()
    regex_feats = regex_extractor.transform(texts)
    logger.info("Regex features shape: %s", regex_feats.shape)

    # Fuse: 1024 + 38 = 1062 dimensions
    logger.info("Fusing features...")
    from sklearn.preprocessing import StandardScaler
    
    # Scale regex features
    if feat_cfg.get("scale_regex", True):
        scaler = StandardScaler()
        regex_scaled = scaler.fit_transform(regex_feats)
        
        # Save scaler
        scaler_path = Path(data_cfg["artifacts_dir"])
        scaler_path.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump(scaler, scaler_path / "regex_scaler.pkl")
    else:
        regex_scaled = regex_feats

    # Concatenate
    X = np.hstack([embeddings, regex_scaled])
    logger.info("Final feature matrix: %s (1024 + 38 = 1062)", X.shape)

    # Save
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        processed_dir / "features.npz",
        X=X,
        y=np.array(labels),
        embedding_dim=embeddings.shape[1],
        regex_dim=regex_feats.shape[1]
    )
    logger.info("Saved to %s", processed_dir / "features.npz")


if __name__ == "__main__":
    main()