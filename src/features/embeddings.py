"""
src.features.embeddings
========================
Semantic vectorization using Sentence Transformers with disk caching.
Optimized for BGE-large-en-v1.5 (1024-dim).
"""

import hashlib
import logging
import pickle
from pathlib import Path
from typing import Optional, Union, List

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingExtractor:
    """
    Generates dense semantic embeddings using BGE models.
    BGE-large-en-v1.5: 1024 dimensions, requires normalization.
    """

    MODEL_DIMS = {
        "all-mpnet-base-v2": 768,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "BAAI/bge-small-en-v1.5": 384,
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        batch_size: int = 32,
        cache_dir: Union[str, Path] = "artifacts/embeddings_cache",
        device: str = "cpu",
        normalize: bool = True,
        query_instruction: Optional[str] = None,
        max_seq_length: Optional[int] = 512,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.normalize = normalize
        self.query_instruction = query_instruction or ""
        self.max_seq_length = max_seq_length
        self._model = None

        self.MODEL_DIM = self.MODEL_DIMS.get(model_name, 1024)
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "EmbeddingExtractor initialized | model=%s | dim=%d | normalize=%s",
            model_name, self.MODEL_DIM, normalize
        )

    def encode(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Encode texts to embeddings (N, 1024 for BGE-large)."""
        if not texts:
            return np.zeros((0, self.MODEL_DIM), dtype=np.float32)

        cache_key = self._compute_cache_key(texts)
        cache_path = self.cache_dir / f"{cache_key}_{self.model_name.replace('/', '_')}.pkl"

        if cache_path.exists():
            logger.info("Cache hit — loading from %s", cache_path)
            embeddings = self._load_cache(cache_path)
            if embeddings.shape[1] == self.MODEL_DIM:
                return embeddings
            logger.warning("Dimension mismatch, re-encoding...")
            cache_path.unlink()

        logger.info("Encoding %d texts with %s...", len(texts), self.model_name)
        model = self._get_model()
        
        # Apply instruction prefix for BGE if provided
        if self.query_instruction:
            texts = [self.query_instruction + t for t in texts]
        
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            device=self.device,
            normalize_embeddings=self.normalize,
        )
        embeddings = embeddings.astype(np.float32)

        self._save_cache(cache_path, embeddings)
        logger.info("Embeddings shape: %s", embeddings.shape)
        return embeddings

    def get_dimension(self) -> int:
        return self.MODEL_DIM

    def _get_model(self):
        """Load SentenceTransformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("pip install sentence-transformers") from exc
            
            logger.info("Loading model: %s", self.model_name)
            
            # Load without max_seq_length in constructor
            self._model = SentenceTransformer(self.model_name, device=self.device)
            
            # Set max_seq_length after loading
            if self.max_seq_length is not None:
                self._model.max_seq_length = self.max_seq_length
                logger.info("Set max_seq_length to %d", self.max_seq_length)
                
        return self._model

    def _compute_cache_key(self, texts: List[str]) -> str:
        config_str = f"{self.model_name}|norm={self.normalize}"
        combined = config_str + "\n" + "\n".join(texts)
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _save_cache(path: Path, embeddings: np.ndarray) -> None:
        with open(path, "wb") as f:
            pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _load_cache(path: Path) -> np.ndarray:
        with open(path, "rb") as f:
            return pickle.load(f)

    def clear_cache(self) -> int:
        deleted = 0
        for pkl_file in self.cache_dir.glob("*.pkl"):
            pkl_file.unlink()
            deleted += 1
        logger.info("Cleared %d cached files.", deleted)
        return deleted