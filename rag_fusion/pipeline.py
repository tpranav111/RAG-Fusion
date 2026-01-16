import logging
from dataclasses import dataclass
from typing import Dict, List

from rag_fusion.config import Config
from rag_fusion.data import Document, load_documents, write_synthetic_documents
from rag_fusion.embeddings import EmbeddingModel
from rag_fusion.llm import LLMConfig, LocalHFClient
from rag_fusion.prompts import QUERY_PROMPT, ANSWER_PROMPT
from rag_fusion.rrf import reciprocal_rank_fusion
from rag_fusion.vector_store import RetrievedDoc, VectorStore
from rag_fusion.utils import build_context, preview_text

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.pipeline")


@dataclass
class PipelineResult:
    query_variants: List[str]
    per_query_results: Dict[str, List[RetrievedDoc]]
    fused_results: List[RetrievedDoc]
    answer: str


class RagFusionPipeline:
    def __init__(self, config: Config):
        self._config = config
        self._embedder = EmbeddingModel(config.embedding_model_path)
        self._llm = LocalHFClient(LLMConfig(
            model_path=config.llm_model_path,
            n_ctx=config.llm_ctx,
            n_threads=config.llm_threads,
            n_gpu_layers=config.llm_gpu_layers,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_generation_tokens,
        ))

    def _load_or_create_documents(self) -> List[Document]:
        documents = load_documents(self._config.data_dir, self._config.chunk_size, self._config.chunk_overlap)
        if documents:
            return documents
        logging.info("No documents found; generating synthetic samples")
        return write_synthetic_documents(self._config.data_dir)

    def _build_or_load_index(self, documents: List[Document], rebuild: bool) -> VectorStore:
        logger.info("Preparing vector index")
        sample_vectors = self._embedder.embed([doc.text for doc in documents[:1]])
        store = VectorStore(self._config.index_dir, sample_vectors.shape[1])
        if store.exists() and not rebuild:
            store.load()
            logger.info("Loaded existing index")
            return store

        vectors = self._embedder.embed([doc.text for doc in documents])
        store.build(vectors, documents)
        logger.info("Built new index")
        return store

    def _generate_queries(self, query: str) -> List[str]:
        prompt = QUERY_PROMPT.format(num_queries=self._config.num_queries, question=query)
        queries = self._llm.generate_queries(prompt, self._config.num_queries)
        logger.info("Query variants: %s", queries)
        return queries

    def _retrieve(self, store: VectorStore, queries: List[str]) -> Dict[str, List[RetrievedDoc]]:
        results = {}
        for q in queries:
            q_vec = self._embedder.embed([q])
            results[q] = store.search(q_vec, self._config.top_k)
            logger.info(
                "Top results for query '%s': %s",
                preview_text(q, 120),
                [(doc.doc_id, round(doc.score, 4)) for doc in results[q]],
            )
        return results

    def _fuse(self, results: Dict[str, List[RetrievedDoc]]) -> List[RetrievedDoc]:
        ranked_lists = {
            query: [doc.doc_id for doc in docs]
            for query, docs in results.items()
        }
        fused = reciprocal_rank_fusion(ranked_lists, k=self._config.rrf_k)
        by_id = {}
        for docs in results.values():
            for doc in docs:
                by_id[doc.doc_id] = doc
        fused_docs = [
            RetrievedDoc(doc_id=doc_id, text=by_id[doc_id].text, score=score, metadata=by_id[doc_id].metadata)
            for doc_id, score in fused.items()
        ]
        logger.info("Fused ranking: %s", [(doc.doc_id, round(doc.score, 4)) for doc in fused_docs])
        return fused_docs

    def _answer(self, query: str, fused_docs: List[RetrievedDoc]) -> str:
        context_docs = fused_docs[: self._config.max_context_docs]
        context = build_context(context_docs)
        logger.info("Assembled context from %d docs, length=%d", len(context_docs), len(context))
        prompt = ANSWER_PROMPT.format(question=query, context=context)
        return self._llm.generate(prompt, stop_sequences=["<END>"])

    def run(self, query: str, rebuild_index: bool = False) -> PipelineResult:
        logger.info("Starting RAG Fusion pipeline")
        documents = self._load_or_create_documents()
        store = self._build_or_load_index(documents, rebuild_index)
        query_variants = self._generate_queries(query)
        if not query_variants:
            query_variants = [query]
        results = self._retrieve(store, query_variants)
        fused = self._fuse(results)
        answer = self._answer(query, fused)
        logger.info("Pipeline complete")
        return PipelineResult(
            query_variants=query_variants,
            per_query_results=results,
            fused_results=fused,
            answer=answer,
        )
