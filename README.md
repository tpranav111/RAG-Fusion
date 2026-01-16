# RAG Fusion

Local-first RAG Fusion pipeline that combines multi-query expansion with Reciprocal Rank Fusion (RRF), FAISS vector search, and a locally hosted LLM for grounded answer synthesis. Built for deterministic runs, reproducible indexing, and offline usage.

## Highlights
- Query expansion + multi-query retrieval + RRF fusion
- Persistent FAISS index with metadata store
- Structured logging with verbose execution trace
- Deterministic seeding and timestamped outputs
- Tests and CI pipeline included

## Architecture
```
User Query
   |
   v
LLM Query Expansion  --->  Query Variants
   |
   v
Embeddings  --->  FAISS Search (per query)
   |
   v
Reciprocal Rank Fusion (RRF)
   |
   v
Context Builder  --->  LLM Answer Generation
   |
   v
Output Report (timestamped)
```

## Repository Layout
```
rag_fusion/
  config.py        # config + defaults
  data.py          # document ingestion + chunking + synthetic fallback
  embeddings.py    # local embedding model wrapper
  llm.py           # local HF LLM client + stop sequences
  pipeline.py      # orchestration
  prompts.py       # prompts for query and answer
  rrf.py           # fusion logic
  vector_store.py  # FAISS + metadata persistence
tests/             # unit tests (chunking, RRF, vector store)
.github/workflows  # CI
```

## Requirements
- Local HF model directory for the LLM (cached or downloaded)
- Local sentence-transformers model directory for embeddings

## Quickstart
1. Create and activate a virtual environment.
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Run:
```bash
python main.py \
  --query "impact of climate change" \
  --llm-model "...\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct" \
  --embedding-model "...\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2"
```

Verbose execution trace:
```bash
python main.py \
  --query "impact of climate change" \
  --llm-model "...\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct" \
  --embedding-model "...\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2" \
  --verbose
```

## Outputs
- Console: query variants, fused ranking, final answer
- File: `output/rag_fusion_output_YYYYMMDD_HHMMSS.txt` includes:
  - user query
  - query variants
  - per-query retrieved doc IDs and ranks
  - fused ranking
  - final answer

## Data and Indexing
- Documents: `./data/*.txt` (auto-chunked with overlap)
- Index: `./index/index.faiss`
- Metadata: `./index/metadata.jsonl`
- If `./data` is empty, synthetic documents are generated for a runnable baseline
- Use `--rebuild-index` to force re-indexing

## Execution Flow (Detailed)
1. Parse CLI args, seed RNG, build `Config`.
2. Load and chunk documents (or generate synthetic corpus).
3. Embed chunks and build/load FAISS index + metadata.
4. Generate diverse query variants using the local LLM.
5. Retrieve top-k chunks per query.
6. Fuse rankings with RRF for robust recall.
7. Build context from top fused chunks.
8. Generate grounded answer with stop sequences.
9. Persist output report with timestamp.

## Testing
```bash
pip install -r requirements-dev.txt
pytest
```

CI runs tests on Windows via GitHub Actions (`.github/workflows/tests.yml`).

## Design Rationale
- RRF favors documents appearing across multiple query formulations.
- FAISS IndexFlatIP + normalized embeddings yields cosine similarity with low overhead.
- Local HF models allow offline, controlled execution environments.
- Output persistence enables reproducible evaluation and audit trails.

## Limitations
- Flat FAISS index is linear for large corpora (no ANN acceleration).
- Fixed-size chunking (upgrade path below).
- CPU inference for LLMs can be slow for large models.

## Roadmap Ideas
- Semantic and structure-aware chunking
- Hybrid retrieval (BM25 + dense)
- Cross-encoder reranker post-fusion
- Context compression before answer generation
- Evaluation harness with Recall@k and faithfulness metrics
