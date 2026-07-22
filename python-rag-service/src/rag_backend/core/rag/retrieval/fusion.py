# rag-tier: inner
"""Pure rank-combination helpers consumed by the retrieval engines.
"""
from collections import defaultdict
from typing import Callable, Dict, List, Literal, Optional, Sequence

from rag_backend.core.rag.retrieval.types import (
    ArmContribution,
    FusionProvenance,
    FusionResult,
    ScoredCandidate,
)


def rrf_fuse(
    ranked_lists: Sequence[Sequence[ScoredCandidate]],
    k: int = 60,
    arm_names: Optional[Sequence[str]] = None,
) -> FusionResult:
    """Fuse ranked lists by Reciprocal Rank Fusion, recording per-arm provenance.
    """
    if not ranked_lists:
        return FusionResult(
            candidates=[],
            provenance=FusionProvenance(arms=[], per_chunk_contributions={}),
        )
    if arm_names is None:
        arm_names = [f"arm_{i}" for i in range(len(ranked_lists))]
    elif len(arm_names) != len(ranked_lists):
        raise ValueError(
            f"rrf_fuse: arm_names length ({len(arm_names)}) must equal "
            f"ranked_lists length ({len(ranked_lists)})."
        )

    scores: Dict[str, float] = defaultdict(float)
    contribs: Dict[str, List[ArmContribution]] = defaultdict(list)
    for arm_name, ranking in zip(arm_names, ranked_lists):
        for rank_zero_indexed, candidate in enumerate(ranking):
            scores[candidate.unit_id] += 1.0 / (k + rank_zero_indexed + 1)
            contribs[candidate.unit_id].append(
                ArmContribution(arm=arm_name, rank=rank_zero_indexed + 1)
            )

    sorted_ids = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    fused_candidates = [
        ScoredCandidate(unit_id=uid, score=s) for uid, s in sorted_ids
    ]
    return FusionResult(
        candidates=fused_candidates,
        provenance=FusionProvenance(
            arms=list(arm_names),
            per_chunk_contributions={
                uid: contribs[uid] for uid, _ in sorted_ids
            },
        ),
    )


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