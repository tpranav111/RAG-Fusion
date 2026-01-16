import os
import random
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rag_fusion.vector_store import RetrievedDoc


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_context(docs: Iterable["RetrievedDoc"]) -> str:
    parts = []
    for doc in docs:
        parts.append(f"[Source: {doc.doc_id}]\n{doc.text}")
    return "\n\n".join(parts)


def preview_text(text: str, limit: int = 200) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
