"""
src.evaluation.metrics
========================
Standard classification metrics using scikit-learn.

Key public API:
    calculate_metrics(y_true, y_pred) -> dict
"""

import logging
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)

logger = logging.getLogger(__name__)


def calculate_metrics(
    y_true,
    y_pred,
    labels: Optional[list] = None,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """
    Compute standard multi-class classification metrics.

    Parameters
    ----------
    y_true : array-like, shape (N,)
        Ground-truth class labels.
    y_pred : array-like, shape (N,)
        Predicted class labels.
    labels : list, optional
        Ordered list of class labels for the report.
        Inferred from y_true if not provided.
    output_dir : str, optional
        If provided, saves the classification report as a text file.
    verbose : bool
        Print metrics to stdout. Default True.

    Returns
    -------
    dict with keys:
        - accuracy        : float
        - macro_f1        : float
        - weighted_f1     : float
        - report          : str  (full sklearn classification report)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}"
        )

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, average="weighted", zero_division=0)
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report,
    }

    if verbose:
        logger.info("=" * 60)
        logger.info("Evaluation Metrics")
        logger.info("=" * 60)
        logger.info("  Accuracy    : %.4f", accuracy)
        logger.info("  Macro F1    : %.4f", macro_f1)
        logger.info("  Weighted F1 : %.4f", weighted_f1)
        logger.info("\nClassification Report:\n%s", report)

    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("Evaluation Metrics\n")
            f.write("=" * 60 + "\n")
            f.write(f"Accuracy    : {accuracy:.4f}\n")
            f.write(f"Macro F1    : {macro_f1:.4f}\n")
            f.write(f"Weighted F1 : {weighted_f1:.4f}\n")
            f.write("\nClassification Report:\n")
            f.write(report)
        logger.info("Classification report saved to %s", report_path)

    return metrics
