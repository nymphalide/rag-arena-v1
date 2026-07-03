# rag-tier: inner
from typing import Sequence

from rag_backend.core.rag.retrieval.types import ScoredCandidate


def score_spread(ranked: Sequence[ScoredCandidate]) -> float:
    """Return ``max_score - min_score`` over the list.
    """
    if len(ranked) < 2:
        return 0.0
    return max(c.score for c in ranked) - min(c.score for c in ranked)