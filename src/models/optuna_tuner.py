"""
src.models.optuna_tuner
========================
Hyperparameter optimization using Optuna for the Stacking Ensemble components.
"""

import logging
from typing import Dict, Any

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import make_scorer, f1_score
from sklearn.ensemble import StackingClassifier

try:
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
except ImportError:
    LGBMClassifier = None

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """
    Handles hyperparameter tuning for base models using Optuna.
    """

    def __init__(self, n_trials: int = 50, random_state: int = 42):
        self.n_trials = n_trials
        self.random_state = random_state
        self.label_encoder = LabelEncoder()

    def tune(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Runs the full Optuna study for base models.
        """
        y_encoded = self.label_encoder.fit_transform(y)
        
        logger.info("Starting Optuna optimization (trials=%d)...", self.n_trials)
        
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self._objective(trial, X, y_encoded),
            n_trials=self.n_trials,
            n_jobs=1,
        )

        logger.info("Optimization complete.")
        logger.info("Best value (Macro F1): %.4f", study.best_value)
        
        return study.best_params

    def _objective(self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
        """
        Optimization objective: Tune both LGBM and Logistic Regression.
        """
        # 1. Suggest LightGBM params
        lgbm_params = {
            "n_estimators": trial.suggest_int("lgbm_n_estimators", 300, 1200),
            "learning_rate": trial.suggest_float("lgbm_learning_rate", 0.01, 0.1),
            "num_leaves": trial.suggest_int("lgbm_num_leaves", 31, 255),
            "max_depth": trial.suggest_int("lgbm_max_depth", -1, 15),
            "min_child_samples": trial.suggest_int("lgbm_min_child_samples", 5, 50),
            "subsample": trial.suggest_float("lgbm_subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("lgbm_colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("lgbm_reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("lgbm_reg_lambda", 0.0, 1.0),
            "class_weight": "balanced",
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }

        # 2. Suggest Logistic Regression params
        lr_params = {
            "C": trial.suggest_float("lr_C", 0.01, 10.0, log=True),
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": self.random_state,
            "n_jobs": -1,
        }

        # Base estimators for stacking
        estimators = [
            ("lgbm", LGBMClassifier(**lgbm_params)),
            ("lr", LogisticRegression(**lr_params))
        ]
        
        # Meta model
        final_estimator = LogisticRegression(class_weight="balanced", random_state=self.random_state)
        
        # Full Stacking model for validation
        model = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            stack_method="predict_proba",
            passthrough=True,
            n_jobs=-1,
            cv=3
        )

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        macro_f1_scorer = make_scorer(f1_score, average="macro", zero_division=0)
        
        # Cross-validation
        scores = cross_val_score(model, X, y, cv=skf, scoring=macro_f1_scorer, n_jobs=1)
        
        return float(np.mean(scores))

def parse_best_params(best_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parses flat Optuna params back into nested model config.
    """
    parsed = {
        "lightgbm": {},
        "logistic_regression": {}
    }
    
    for k, v in best_params.items():
        if k.startswith("lgbm_"):
            parsed["lightgbm"][k.replace("lgbm_", "")] = v
        elif k.startswith("lr_"):
            parsed["logistic_regression"][k.replace("lr_", "")] = v
            
    return parsed
