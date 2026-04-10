"""
src.features.build_features
===========================
Helper function to extract and combine features (embeddings + regex).
"""

import logging
from pathlib import Path
from typing import List

import numpy as np
import yaml

from src.features.embeddings import EmbeddingExtractor
from src.features.regex_features import RegexFeatureExtractor

logger = logging.getLogger(__name__)

def build_features(texts: List[str], fit: bool = False, config_path: str = "config.yaml") -> np.ndarray:
    """
    Build features using the same pipeline as training:
    1. Extract embeddings.
    2. Extract regex features.
    3. Scale regex features (fit/transform).
    4. Concatenate and return.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    emb_cfg = cfg.get("embeddings", {})
    feat_cfg = cfg.get("features", {})

    logger.info("Extracting embeddings...")
    extractor = EmbeddingExtractor(
        model_name=emb_cfg.get("model_name", "all-mpnet-base-v2"),
        batch_size=emb_cfg.get("batch_size", 64),
        cache_dir=emb_cfg.get("cache_dir", "artifacts/embeddings_cache"),
        device=emb_cfg.get("device", "cpu"),
        normalize=emb_cfg.get("normalize", True),
        max_seq_length=emb_cfg.get("max_seq_length", 512),
    )
    
    # We do not need to show progress output dynamically right now to preserve clean logs
    embeddings = extractor.encode(texts, show_progress=False)
    
    logger.info("Extracting regex features...")
    regex_extractor = RegexFeatureExtractor()
    regex_feats = regex_extractor.transform(texts)

    from sklearn.preprocessing import StandardScaler
    import joblib

    scale_regex = feat_cfg.get("scale_regex", True)
    if scale_regex:
        scaler_path = Path(data_cfg.get("artifacts_dir", "artifacts")) / "regex_scaler.pkl"
        
        if fit:
            scaler = StandardScaler()
            regex_scaled = scaler.fit_transform(regex_feats)
            scaler_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(scaler, scaler_path)
            logger.info(f"Fitted and saved scaler to {scaler_path}")
        else:
            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
                regex_scaled = scaler.transform(regex_feats)
                logger.info(f"Loaded and applied scaler from {scaler_path}")
            else:
                logger.warning(f"Scaler not found at {scaler_path}, returning unscaled features")
                regex_scaled = regex_feats
    else:
        regex_scaled = regex_feats

    X = np.hstack([embeddings, regex_scaled])
    logger.info(f"Feature extraction complete. Matrix shape: {X.shape}")
    return X
