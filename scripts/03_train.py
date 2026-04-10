"""
scripts/03_train.py
====================
Upgraded training pipeline with Stacking Ensemble, Optuna tuning, and threshold optimization.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import HybridClassifier
from src.models.optuna_tuner import HyperparameterTuner, parse_best_params
from src.evaluation import calculate_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("03_train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning")
    parser.add_argument("--trials", type=int, default=30, help="Number of Optuna trials")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    eval_cfg = cfg.get("evaluation", {})

    features_path = Path(data_cfg["processed_dir"]) / "features.npz"
    artifacts_dir = Path(data_cfg["artifacts_dir"])
    model_path = artifacts_dir / "model.joblib"
    best_params_path = Path("configs/best_params.yaml")

    # 1. Load feature matrix
    logger.info("Loading features from: %s", features_path)
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run 02_build_features.py first.")

    data = np.load(features_path, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    logger.info("Feature matrix: %s | Labels: %s", X.shape, y.shape)

    # 2. Split into train/validation (Stratified)
    test_size = eval_cfg.get("test_size", 0.2)
    random_state = eval_cfg.get("random_state", 42)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    logger.info("Train set: %d | Validation set: %d", len(X_train), len(X_val))

    # 3. Hyperparameter Tuning (Optional)
    current_lgbm_params = model_cfg.get("lightgbm", {})
    current_lr_params = model_cfg.get("logistic_regression", {})

    if args.tune:
        logger.info("=" * 60)
        logger.info("RUNNING OPTUNA HYPERPARAMETER TUNING")
        logger.info("=" * 60)
        tuner = HyperparameterTuner(n_trials=args.trials, random_state=random_state)
        best_params_flat = tuner.tune(X_train, y_train)
        
        # Parse and save best params
        tuned_configs = parse_best_params(best_params_flat)
        
        with open(best_params_path, "w") as f:
            yaml.dump(tuned_configs, f, indent=2)
            
        logger.info("Best parameters saved to %s", best_params_path)
        
        # Update current params for final training
        current_lgbm_params.update(tuned_configs["lightgbm"])
        current_lr_params.update(tuned_configs["logistic_regression"])

    # 4. Train final Stacking Model
    logger.info("=" * 60)
    logger.info("TRAINING FINAL STACKING ENSEMBLE")
    logger.info("=" * 60)
    
    classifier = HybridClassifier(
        lgbm_params=current_lgbm_params,
        lr_params=current_lr_params,
        stacking_params={"passthrough": True, "cv": 5}
    )
    
    classifier.fit(X_train, y_train)

    # 5. Threshold Optimization
    logger.info("=" * 60)
    logger.info("OPTIMIZING DECISION THRESHOLDS")
    logger.info("=" * 60)
    classifier.optimize_thresholds(X_val, y_val, metric="f1")

    # 6. Evaluation (Base Predictions vs. Threshold Predictions)
    logger.info("=" * 60)
    logger.info("EVALUATION")
    logger.info("=" * 60)
    
    output_dir = Path(eval_cfg.get("output_dir", "artifacts/evaluation"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Standard Argmax Comparison
    logger.info("Evaluating Standard Predictions (Argmax)...")
    y_pred_std = classifier.predict(X_val)
    metrics_std = calculate_metrics(y_val, y_pred_std, output_dir=output_dir / "standard")
    
    # Threshold Comparison
    logger.info("Evaluating Threshold-Optimized Predictions...")
    y_pred_thresh = classifier.predict_with_threshold(X_val)
    metrics_thresh = calculate_metrics(y_val, y_pred_thresh, output_dir=output_dir / "optimized")

    # Logging Improvements
    logger.info("\n--- FINAL METRICS (Validation Set) ---")
    logger.info("Method: Argmax vs Optimized Thresholds")
    logger.info("Accuracy:  %.4f -> %.4f", metrics_std["accuracy"], metrics_thresh["accuracy"])
    logger.info("Macro F1:  %.4f -> %.4f", metrics_std["macro_f1"], metrics_thresh["macro_f1"])
    
    logger.info("\nPer-Class F1 (Optimized):")
    for cls, score in metrics_thresh.get("per_class_f1", {}).items():
        logger.info(f"  {cls}: {score:.4f}")

    # 7. Save model
    classifier.save(model_path)
    
    total_time = (time.time() - start_time) / 60
    logger.info("\nTotal training time: %.2f minutes", total_time)
    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()