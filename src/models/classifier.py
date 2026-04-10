"""
src.models.classifier
======================
Stacking ensemble classifier combining LightGBM and Logistic Regression.
Uses sklearn.ensemble.StackingClassifier with Logistic Regression as meta-model.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Optional, Union, Dict, List

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


class HybridClassifier:
    """
    Stacking ensemble of LightGBM and Logistic Regression models.

    Parameters
    ----------
    lgbm_params : dict
        Parameters passed to lightgbm.LGBMClassifier.
    lr_params : dict
        Parameters passed to sklearn.linear_model.LogisticRegression.
    stacking_params : dict
        Additional parameters for StackingClassifier.
    """

    def __init__(
        self,
        lgbm_params: Optional[dict] = None,
        lr_params: Optional[dict] = None,
        stacking_params: Optional[dict] = None,
    ) -> None:
        # Default hyperparameters
        default_lgbm = dict(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=7,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            importance_type="gain",
        )
        default_lr = dict(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        )

        self._lgbm_params = {**default_lgbm, **(lgbm_params or {})}
        self._lr_params = {**default_lr, **(lr_params or {})}
        self._stacking_params = stacking_params or {}

        self._stacking_model = None
        self._label_encoder = LabelEncoder()
        self._classes: Optional[np.ndarray] = None
        self._is_fitted = False
        
        # Threshold optimization storage
        self._optimized_thresholds: Optional[Dict[str, float]] = None

        logger.info("HybridClassifier (Stacking) initialized")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridClassifier":
        """
        Train the stacking ensemble.
        """
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed. Run: pip install lightgbm"
            ) from exc

        y_encoded = self._label_encoder.fit_transform(y)
        self._classes = self._label_encoder.classes_

        logger.info(
            "Training HybridClassifier | samples=%d | features=%d | classes=%d",
            X.shape[0], X.shape[1], len(self._classes),
        )

        # Define base estimators
        estimators = [
            ("lgbm", LGBMClassifier(**self._lgbm_params)),
            ("lr", LogisticRegression(**self._lr_params))
        ]

        # Define meta-model
        final_estimator = LogisticRegression(class_weight="balanced", random_state=42)

        # Initialize and fit StackingClassifier
        self._stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            stack_method="predict_proba",
            passthrough=self._stacking_params.get("passthrough", True),
            n_jobs=-1,
            cv=self._stacking_params.get("cv", 5)
        )

        logger.info("Fitting StackingClassifier...")
        self._stacking_model.fit(X, y_encoded)
        logger.info("Stacking ensemble training complete.")

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Threshold Optimization
    # ------------------------------------------------------------------

    def optimize_thresholds(self, X: np.ndarray, y: np.ndarray, metric: str = "f1") -> Dict[str, float]:
        """
        Find optimal decision threshold for each class to maximize Macro F1.
        """
        self._check_fitted()
        y_encoded = self._label_encoder.transform(y)
        y_bin = label_binarize(y_encoded, classes=range(len(self._classes)))
        proba = self.predict_proba(X)
        
        best_thresholds = {}
        
        for i, class_name in enumerate(self._classes):
            best_thresh = 0.5
            best_score = 0.0
            
            # Grid search thresholds from 0.05 to 0.95
            for thresh in np.arange(0.05, 1.0, 0.05):
                preds = (proba[:, i] >= thresh).astype(int)
                
                if metric == "f1":
                    score = f1_score(y_bin[:, i], preds, zero_division=0)
                elif metric == "precision":
                    score = precision_score(y_bin[:, i], preds, zero_division=0)
                elif metric == "recall":
                    score = recall_score(y_bin[:, i], preds, zero_division=0)
                
                if score > best_score:
                    best_score = score
                    best_thresh = thresh
            
            best_thresholds[class_name] = float(round(best_thresh, 2))
            logger.info(f"Optimized threshold for {class_name}: {best_thresh:.2f} (score={best_score:.3f})")
        
        self._optimized_thresholds = best_thresholds
        return best_thresholds

    def predict_with_threshold(self, X: np.ndarray, thresholds: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Predict labels using per-class thresholds.
        """
        self._check_fitted()
        if thresholds is None:
            thresholds = self._optimized_thresholds or {cls: 0.5 for cls in self._classes}
        
        proba = self.predict_proba(X)
        
        predictions = []
        for p in proba:
            adjusted_scores = []
            for i, cls in enumerate(self._classes):
                threshold = thresholds.get(cls, 0.5)
                # Score relative to threshold
                adjusted_scores.append(p[i] / threshold)
            
            best_idx = np.argmax(adjusted_scores)
            predictions.append(self._classes[best_idx])
        
        return np.array(predictions)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return class probabilities from the meta-model.
        """
        self._check_fitted()
        return self._stacking_model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Return predicted class labels (original string labels).
        """
        self._check_fitted()
        encoded_preds = self._stacking_model.predict(X)
        return self._label_encoder.inverse_transform(encoded_preds)

    def predict_with_confidence(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (predictions, confidence_scores).
        """
        proba = self.predict_proba(X)
        encoded_preds = np.argmax(proba, axis=1)
        confidences = proba.max(axis=1)
        predictions = self._label_encoder.inverse_transform(encoded_preds)
        return predictions, confidences

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, X: np.ndarray, y: np.ndarray, use_thresholds: bool = True) -> dict:
        """
        Compute standard evaluation metrics.
        """
        from src.evaluation.metrics import calculate_metrics
        
        if use_thresholds and self._optimized_thresholds:
            y_pred = self.predict_with_threshold(X)
        else:
            y_pred = self.predict(X)
            
        metrics = calculate_metrics(y, y_pred)
        
        # Plot confusion matrix
        try:
            self._plot_confusion_matrix(y, y_pred)
        except Exception as exc:
            logger.warning("Could not generate confusion matrix: %s", exc)
            
        return metrics

    def _plot_confusion_matrix(
        self, y_true, y_pred, output_dir: str = "artifacts/evaluation"
    ) -> None:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix

        os.makedirs(output_dir, exist_ok=True)
        cm = confusion_matrix(y_true, y_pred, labels=self._classes)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt="d",
            xticklabels=self._classes, yticklabels=self._classes,
            cmap="Blues", ax=ax
        )
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        ax.set_title("Confusion Matrix — Stacking Ensemble")
        plt.tight_layout()
        path = os.path.join(output_dir, "confusion_matrix.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("HybridClassifier saved to %s", path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HybridClassifier":
        path = Path(path)
        classifier = joblib.load(path)
        logger.info("HybridClassifier loaded from %s", path)
        return classifier

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model not trained. Call fit() first.")

    @property
    def classes_(self) -> Optional[np.ndarray]:
        return self._classes

    @property
    def optimized_thresholds(self) -> Optional[Dict[str, float]]:
        return self._optimized_thresholds