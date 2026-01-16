import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np

from rag_fusion.data import Document
from rag_fusion.utils import safe_mkdir

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.vector_store")


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    text: str
    score: float
    metadata: dict


class VectorStore:
    def __init__(self, index_dir: Path, dim: int):
        self.index_dir = index_dir
        self.dim = dim
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.jsonl"
        self.index = faiss.IndexFlatIP(dim)
        self._documents: Dict[str, Document] = {}

    def build(self, embeddings: np.ndarray, documents: List[Document]) -> None:
        if embeddings.shape[0] != len(documents):
            raise ValueError("Embeddings count must match documents count")
        safe_mkdir(self.index_dir)
        logger.info("Building FAISS index at %s", self.index_path)
        self.index.add(embeddings)
        self._documents = {doc.doc_id: doc for doc in documents}
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            for doc in documents:
                record = {"doc_id": doc.doc_id, "text": doc.text, "metadata": doc.metadata}
                f.write(json.dumps(record) + "\n")
        logger.info("Saved FAISS index and metadata")

    def load(self) -> None:
        logger.info("Loading FAISS index from %s", self.index_path)
        self.index = faiss.read_index(str(self.index_path))
        self._documents = {}
        with self.meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                self._documents[record["doc_id"]] = Document(
                    doc_id=record["doc_id"],
                    text=record["text"],
                    metadata=record["metadata"],
                )
        logger.info("Loaded %d documents into metadata store", len(self._documents))

    def exists(self) -> bool:
        return self.index_path.exists() and self.meta_path.exists()

    def search(self, query_vector: np.ndarray, top_k: int) -> List[RetrievedDoc]:
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        logger.debug("Searching FAISS index top_k=%d", top_k)
        scores, indices = self.index.search(query_vector, top_k)
        doc_ids = list(self._documents.keys())
        results: List[RetrievedDoc] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc_id = doc_ids[idx]
            doc = self._documents[doc_id]
            results.append(RetrievedDoc(doc_id=doc.doc_id, text=doc.text, score=float(score), metadata=doc.metadata))
        logger.debug("Search returned %d results", len(results))
        return results
