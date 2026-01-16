import argparse
import logging
from datetime import datetime
from pathlib import Path

from rag_fusion.config import Config
from rag_fusion.pipeline import RagFusionPipeline
from rag_fusion.utils import safe_mkdir, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-only RAG Fusion pipeline")
    parser.add_argument("--query", required=True, help="User query")
    parser.add_argument("--data-dir", default="data", help="Directory with source documents")
    parser.add_argument("--index-dir", default="index", help="Directory for vector index")
    parser.add_argument("--embedding-model", required=True, help="Local path to embedding model")
    parser.add_argument("--llm-model", required=True, help="Local path to HF model directory")
    parser.add_argument("--num-queries", type=int, default=4, help="Number of query variants")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k results per query")
    parser.add_argument("--fusion-k", type=int, default=60, help="RRF k parameter")
    parser.add_argument("--max-context-docs", type=int, default=6, help="Docs to include in final context")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Enable detailed execution logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="[%(levelname)s] %(message)s")

    set_global_seed(args.seed)

    config = Config(
        data_dir=Path(args.data_dir),
        index_dir=Path(args.index_dir),
        embedding_model_path=Path(args.embedding_model),
        llm_model_path=Path(args.llm_model),
        num_queries=args.num_queries,
        top_k=args.top_k,
        rrf_k=args.fusion_k,
        max_context_docs=args.max_context_docs,
    )

    pipeline = RagFusionPipeline(config)
    result = pipeline.run(query=args.query, rebuild_index=args.rebuild_index)

    output_lines = [
        "=== Query Variants ===",
        *result.query_variants,
        "\n=== Fused Results ===",
        *[f"{i+1}. {doc.doc_id} (score={doc.score:.4f})" for i, doc in enumerate(result.fused_results)],
        "\n=== Answer ===",
        result.answer,
    ]
    print("\n".join(output_lines))

    output_dir = Path("output")
    safe_mkdir(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"rag_fusion_output_{timestamp}.txt"
    with output_path.open("w", encoding="utf-8") as f:
        f.write("=== User Query ===\n")
        f.write(args.query + "\n\n")
        f.write("=== Query Variants ===\n")
        f.write("\n".join(result.query_variants) + "\n\n")
        f.write("=== Retrieved Documents (per query) ===\n")
        for query, docs in result.per_query_results.items():
            f.write(f"- Query: {query}\n")
            for i, doc in enumerate(docs, start=1):
                f.write(f"  {i}. {doc.doc_id} (score={doc.score:.4f})\n")
            f.write("\n")
        f.write("=== Fused Results ===\n")
        for i, doc in enumerate(result.fused_results, start=1):
            f.write(f"{i}. {doc.doc_id} (score={doc.score:.4f})\n")
        f.write("\n=== Answer ===\n")
        f.write(result.answer + "\n")

    logging.info("Saved output to %s", output_path)


if __name__ == "__main__":
    main()
