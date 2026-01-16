import tempfile
from pathlib import Path

import numpy as np

from rag_fusion.data import Document
from rag_fusion.vector_store import VectorStore


def test_vector_store_persistence_and_search():
    docs = [
        Document(doc_id="doc1", text="alpha", metadata={"source": "a.txt"}),
        Document(doc_id="doc2", text="beta", metadata={"source": "b.txt"}),
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")

    with tempfile.TemporaryDirectory() as tmpdir:
        index_dir = Path(tmpdir)
        store = VectorStore(index_dir, dim=2)
        store.build(embeddings, docs)
        assert store.exists()

        results = store.search(np.array([1.0, 0.0], dtype="float32"), top_k=1)
        assert results[0].doc_id == "doc1"

        loaded = VectorStore(index_dir, dim=2)
        loaded.load()
        results_loaded = loaded.search(np.array([0.0, 1.0], dtype="float32"), top_k=1)
        assert results_loaded[0].doc_id == "doc2"
