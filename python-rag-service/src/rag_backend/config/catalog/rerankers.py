"""Curated catalog of cross-encoder reranker profiles.
"""
from typing import Dict, List

from rag_backend.core.models.inference.profiles import InProcessRerankerProfile


class UnknownRerankerError(ValueError):
    """Raised when a requested reranker name is not in the catalog."""


NAMED_RERANKERS: Dict[str, InProcessRerankerProfile] = {
    "bge_reranker_v2_m3": InProcessRerankerProfile(
        type="in_process_reranker",
        provider="huggingface",
        model="BAAI/bge-reranker-v2-m3",
    ),
}


def available_rerankers() -> List[str]:
    """The sorted list of reranker names the catalog holds."""
    return sorted(NAMED_RERANKERS)


def load_reranker(name: str) -> InProcessRerankerProfile:
    """Resolve a catalog reranker name to its typed profile.
    """
    if name not in NAMED_RERANKERS:
        raise UnknownRerankerError(
            f"Unknown reranker {name!r}. "
            f"Available catalog rerankers: {available_rerankers()}. "
            f"To run a new reranker, add it to "
            f"config/catalog/rerankers.py."
        )
    return NAMED_RERANKERS[name]