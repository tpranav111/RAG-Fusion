import logging
from pathlib import Path
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.embeddings")


class EmbeddingModel:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(f"Embedding model not found: {model_path}")
        resolved = self._resolve_model_dir(model_path)
        self._model = SentenceTransformer(str(resolved))
        logger.info("Embedding model loaded from %s", resolved)

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        items = list(texts)
        logger.debug("Embedding %d text items", len(items))
        vectors = self._model.encode(items, normalize_embeddings=True)
        if not isinstance(vectors, np.ndarray):
            vectors = np.array(vectors)
        return vectors.astype("float32")

    @staticmethod
    def _resolve_model_dir(model_path: Path) -> Path:
        config_path = model_path / "config.json"
        if config_path.exists():
            return model_path
        snapshots_dir = model_path / "snapshots"
        if snapshots_dir.exists():
            snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()]
            if snapshots:
                selected = max(snapshots, key=lambda p: p.stat().st_mtime)
                logger.info("Resolved embedding snapshot directory: %s", selected)
                return selected
        return model_path
