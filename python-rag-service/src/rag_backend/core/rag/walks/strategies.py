# rag-tier: inner
"""Strategy registry: named compositions of leaves.
"""
from typing import Callable, Dict, List

from rag_backend.core.rag.walks.leaves import (
    WalkCallables,
    _compose,
    _walk_ancestors,
    _walk_descendants,
    _walk_outgoing_refs,
)
from rag_backend.core.rag.walks.types import WalkEdge, WalkedUnit, WalkSpec


# ---------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------


def _ancestors_only(
    seed_id: str, spec: WalkSpec, callables: WalkCallables,
) -> List[WalkedUnit]:
    ancestors = _walk_ancestors(
        seed_id,
        callables.parents_of,
        spec.max_depth_per_edge[WalkEdge.PART_OF_UP],
    )
    return _compose([ancestors], seed_id, spec)


def _ancestors_and_descendants(
    seed_id: str, spec: WalkSpec, callables: WalkCallables,
) -> List[WalkedUnit]:
    ancestors = _walk_ancestors(
        seed_id,
        callables.parents_of,
        spec.max_depth_per_edge[WalkEdge.PART_OF_UP],
    )
    descendants = _walk_descendants(
        seed_id,
        callables.children_of,
        spec.max_depth_per_edge[WalkEdge.PART_OF_DOWN],
    )
    return _compose([ancestors, descendants], seed_id, spec)


def _ancestors_descendants_and_references(
    seed_id: str, spec: WalkSpec, callables: WalkCallables,
) -> List[WalkedUnit]:
    ancestors = _walk_ancestors(
        seed_id,
        callables.parents_of,
        spec.max_depth_per_edge[WalkEdge.PART_OF_UP],
    )
    descendants = _walk_descendants(
        seed_id,
        callables.children_of,
        spec.max_depth_per_edge[WalkEdge.PART_OF_DOWN],
    )
    refs = _walk_outgoing_refs(
        seed_id,
        callables.refs_of,
        spec.max_depth_per_edge[WalkEdge.REFERENCES],
    )
    return _compose([ancestors, descendants, refs], seed_id, spec)


# ---------------------------------------------------------------------
# Registry + dispatch
# ---------------------------------------------------------------------


_STRATEGIES: Dict[
    str, Callable[[str, WalkSpec, WalkCallables], List[WalkedUnit]]
] = {
    "ancestors_only": _ancestors_only,
    "ancestors_and_descendants": _ancestors_and_descendants,
    "ancestors_descendants_and_references": _ancestors_descendants_and_references,
}


def dispatch(
    seed_id: str, spec: WalkSpec, callables: WalkCallables,
) -> List[WalkedUnit]:
    try:
        fn = _STRATEGIES[spec.strategy]
    except KeyError:
        raise ValueError(
            f"Unknown walk strategy {spec.strategy!r}. Registered "
            f"strategies: {sorted(_STRATEGIES.keys())}. Add it to "
            f"strategies._STRATEGIES and to WalkSpec.strategy's "
            f"Literal in types.py."
        ) from None
    return fn(seed_id, spec, callables)