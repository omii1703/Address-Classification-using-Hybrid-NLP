"""
src.features.feature_stack
============================
Feature fusion layer that horizontally concatenates embedding features
with scaled structural/regex features into a unified feature matrix.

Key public API:
    HybridFeatureStack.fit_transform(embeddings, regex_feats) -> np.ndarray
    HybridFeatureStack.transform(embeddings, regex_feats) -> np.ndarray
"""

import logging
import pickle
from pathlib import Path
from typing import Optional, Union

import numpy as np
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class HybridFeatureStack:
    """
    Fuses semantic embedding features (768-dim) and structural regex
    features (20-dim) into a combined (788-dim) feature matrix.

    Regex features are optionally standardized using StandardScaler
    fitted on the training set.

    Parameters
    ----------
    scale_regex : bool
        If True, apply StandardScaler to regex features before concatenation.
        Default True.
    embedding_dim : int
        Expected embedding dimensionality (for validation). Default 768.
    regex_dim : int
        Expected regex feature dimensionality (for validation). Default 20.
    """

    def __init__(
        self,
        scale_regex: bool = True,
        embedding_dim: int = 768,
        regex_dim: int = 20,
    ) -> None:
        self.scale_regex = scale_regex
        self.embedding_dim = embedding_dim
        self.regex_dim = regex_dim
        self.output_dim = embedding_dim + regex_dim

        self._scaler: Optional[StandardScaler] = StandardScaler() if scale_regex else None
        self._is_fitted = False

        logger.debug(
            "HybridFeatureStack | emb_dim=%d | regex_dim=%d | scale=%s",
            embedding_dim, regex_dim, scale_regex,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        embeddings: np.ndarray,
        regex_features: np.ndarray,
    ) -> np.ndarray:
        """
        Fit the scaler on training data and return the combined feature matrix.

        Parameters
        ----------
        embeddings : np.ndarray, shape (N, 768)
        regex_features : np.ndarray, shape (N, 20)

        Returns
        -------
        np.ndarray, shape (N, 788)
        """
        self._validate_inputs(embeddings, regex_features)

        if self.scale_regex and self._scaler is not None:
            logger.info("Fitting StandardScaler on regex features …")
            regex_scaled = self._scaler.fit_transform(regex_features)
        else:
            regex_scaled = regex_features

        self._is_fitted = True
        combined = np.hstack([embeddings, regex_scaled]).astype(np.float32)
        logger.info(
            "Feature stack shape (fit_transform): %s", combined.shape
        )
        return combined

    def transform(
        self,
        embeddings: np.ndarray,
        regex_features: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the pre-fitted scaler and return the combined feature matrix.

        Parameters
        ----------
        embeddings : np.ndarray, shape (N, 768)
        regex_features : np.ndarray, shape (N, 20)

        Returns
        -------
        np.ndarray, shape (N, 788)
        """
        self._validate_inputs(embeddings, regex_features)

        if self.scale_regex:
            if not self._is_fitted:
                raise RuntimeError(
                    "HybridFeatureStack must be fit_transformed before calling transform()."
                )
            regex_scaled = self._scaler.transform(regex_features)
        else:
            regex_scaled = regex_features

        combined = np.hstack([embeddings, regex_scaled]).astype(np.float32)
        logger.info("Feature stack shape (transform): %s", combined.shape)
        return combined

    def get_output_dim(self) -> int:
        """Return the total output feature dimension (768 + 20 = 788)."""
        return self.output_dim

    def save_scaler(self, path: Union[str, Path]) -> None:
        """Serialize the fitted scaler to disk."""
        if not self._is_fitted:
            raise RuntimeError("Scaler has not been fitted yet.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._scaler, f)
        logger.info("Scaler saved to %s", path)

    def load_scaler(self, path: Union[str, Path]) -> None:
        """Load a previously serialized scaler from disk."""
        path = Path(path)
        with open(path, "rb") as f:
            self._scaler = pickle.load(f)
        self._is_fitted = True
        logger.info("Scaler loaded from %s", path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_inputs(
        self, embeddings: np.ndarray, regex_features: np.ndarray
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(
                f"embeddings must be 2-D, got shape {embeddings.shape}"
            )
        if regex_features.ndim != 2:
            raise ValueError(
                f"regex_features must be 2-D, got shape {regex_features.shape}"
            )
        if embeddings.shape[0] != regex_features.shape[0]:
            raise ValueError(
                f"Row counts differ: embeddings={embeddings.shape[0]}, "
                f"regex={regex_features.shape[0]}"
            )
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, "
                f"got {embeddings.shape[1]}"
            )
        if regex_features.shape[1] != self.regex_dim:
            raise ValueError(
                f"Expected regex dim {self.regex_dim}, "
                f"got {regex_features.shape[1]}"
            )
