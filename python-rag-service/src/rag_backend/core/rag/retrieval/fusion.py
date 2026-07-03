# rag-tier: inner
"""Pure rank-combination helpers consumed by the retrieval engines.
"""
from collections import defaultdict
from typing import Callable, Dict, List, Literal, Sequence

from rag_backend.core.rag.retrieval.types import ScoredCandidate


def rrf_fuse(
    ranked_lists: Sequence[Sequence[ScoredCandidate]],
    k: int = 60,
) -> List[ScoredCandidate]:
    """Fuse ranked lists by Reciprocal Rank Fusion.
    """
    if not ranked_lists:
        return []
    scores: Dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank_zero_indexed, candidate in enumerate(ranking):
            scores[candidate.unit_id] += 1.0 / (k + rank_zero_indexed + 1)
    return [
        ScoredCandidate(unit_id=uid, score=s)
        for uid, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


_AGGREGATIONS: Dict[str, Callable[[List[float]], float]] = {
    "max": max,
    "sum": sum,
    "mean": lambda xs: sum(xs) / len(xs),
}


def aggregate_by_unit_id(
    candidates: Sequence[ScoredCandidate],
    aggregation: Literal["max", "sum", "mean"] = "max",
) -> List[ScoredCandidate]:
    """Collapse repeated ``unit_id`` entries by the chosen aggregation.
    """
    if not candidates:
        return []
    if aggregation not in _AGGREGATIONS:
        raise ValueError(
            f"Unknown aggregation {aggregation!r}; "
            f"expected one of {sorted(_AGGREGATIONS)}."
        )
    reducer = _AGGREGATIONS[aggregation]

    buckets: Dict[str, List[float]] = defaultdict(list)
    for c in candidates:
        buckets[c.unit_id].append(c.score)

    aggregated = {uid: reducer(scores) for uid, scores in buckets.items()}
    return [
        ScoredCandidate(unit_id=uid, score=s)
        for uid, s in sorted(aggregated.items(), key=lambda kv: (-kv[1], kv[0]))
    ]