from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_dir: Path
    index_dir: Path
    embedding_model_path: Path
    llm_model_path: Path
    num_queries: int = 4
    top_k: int = 5
    rrf_k: int = 60
    max_context_docs: int = 6
    chunk_size: int = 800
    chunk_overlap: int = 120
    llm_ctx: int = 4096
    llm_threads: int = 8
    llm_gpu_layers: int = 0
    temperature: float = 0.2
    top_p: float = 0.9
    max_generation_tokens: int = 512
