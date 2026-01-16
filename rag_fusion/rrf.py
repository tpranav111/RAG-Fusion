import logging
from collections import defaultdict
from typing import Dict, List

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.rrf")


def reciprocal_rank_fusion(ranked_lists: Dict[str, List[str]], k: int = 60) -> Dict[str, float]:
    scores = defaultdict(float)
    for query, docs in ranked_lists.items():
        for rank, doc_id in enumerate(docs):
            scores[doc_id] += 1.0 / (rank + k)
    fused = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
    logger.info("RRF fused %d unique docs", len(fused))
    return fused
