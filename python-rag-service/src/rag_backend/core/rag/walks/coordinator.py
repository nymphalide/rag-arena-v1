# rag-tier: outer
"""``Walks`` -- the public graph-walks engine.
"""
import logging
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rag_backend.core.ports.graph import GraphReadPort
from rag_backend.core.rag.walks.exceptions import SeedNotInGraphError
from rag_backend.core.rag.walks.leaves import WalkCallables
from rag_backend.core.rag.walks.strategies import dispatch
from rag_backend.core.rag.walks.types import (
    WalkEdge,
    WalkResult,
    WalkSpec,
    WalkedUnit,
)

logger = logging.getLogger(__name__)


_MACRO_TEXT_SEPARATOR: str = "\n\n"


class Walks:
    """Graph-walks engine.
    """

    def __init__(self, graph_read: GraphReadPort) -> None:
        self._graph_read = graph_read

    async def walk(
        self, seed_id: str, spec: WalkSpec,
    ) -> Sequence[WalkedUnit]:
        callables = await _load_walk_callables(
            self._graph_read, seed_id, spec,
        )
        walked = dispatch(seed_id, spec, callables)
        logger.info(
            "walk seed=%s strategy=%s walked=%d",
            seed_id, spec.strategy, len(walked),
        )
        return walked

    @staticmethod
    def assemble(
        walked: Sequence[WalkedUnit],
        contents: Mapping[str, str],
    ) -> WalkResult:
        text_parts: List[str] = []
        spans: List[Tuple[int, int]] = []
        cursor = 0
        missing: List[str] = []

        for i, unit in enumerate(walked):
            if i > 0:
                text_parts.append(_MACRO_TEXT_SEPARATOR)
                cursor += len(_MACRO_TEXT_SEPARATOR)

            content = contents.get(unit.unit_id)
            if content is None:
                missing.append(unit.unit_id)
                content = ""

            start = cursor
            text_parts.append(content)
            cursor += len(content)
            spans.append((start, cursor))

        if missing:
            logger.warning(
                "assemble: %d walked id(s) had no hydrated content "
                "(rendered as empty): %s",
                len(missing), missing[:10],  # cap log noise
            )

        return WalkResult(
            walked=tuple(walked),
            macro_text="".join(text_parts),
            unit_char_spans=tuple(spans),
        )


# ---------------------------------------------------------------------
# Private: level-by-level adjacency loader
# ---------------------------------------------------------------------


async def _load_walk_callables(
    graph_read: GraphReadPort,
    seed_id: str,
    spec: WalkSpec,
) -> WalkCallables:
    # Per-edge adjacency mappings, populated level-by-level.
    parents: Dict[str, Optional[str]] = {}
    children: Dict[str, Sequence[str]] = {}
    refs: Dict[str, Sequence[str]] = {}

    # --- PART_OF_UP: load the ancestor chain ---
    # Singular per id (the hierarchy is a tree), so we walk one id at
    # a time up to max_depth. Round-trips bounded by actual depth,
    # not by spec depth -- root termination short-circuits.
    up_depth = spec.max_depth_per_edge[WalkEdge.PART_OF_UP]
    current = seed_id
    seed_checked = False
    for _ in range(up_depth + 1):  # +1 to also cover the seed itself
        lookup = (
            await graph_read.get_part_of_parents_for([current])
        ).get(current)

        if not seed_checked:
            if lookup is None or not lookup.exists:
                raise SeedNotInGraphError(seed_id=seed_id)
            seed_checked = True

        parent_id = lookup.parent_id if lookup is not None else None
        parents[current] = parent_id
        if parent_id is None:
            break  # root reached; ancestor chain ends
        current = parent_id

    # --- PART_OF_DOWN: BFS levels from the seed ---
    down_depth = spec.max_depth_per_edge[WalkEdge.PART_OF_DOWN]
    if down_depth > 0:
        frontier: Set[str] = {seed_id}
        loaded_down: Set[str] = set()
        for _ in range(down_depth):
            to_query = sorted(frontier - loaded_down)
            if not to_query:
                break
            level = await graph_read.get_part_of_children_for(to_query)
            next_frontier: Set[str] = set()
            for unit_id, lookup in level.items():
                children[unit_id] = lookup.child_ids
                loaded_down.add(unit_id)
                next_frontier.update(lookup.child_ids)
            frontier = next_frontier
        # Ensure terminal leaves (in the final frontier) appear in the
        # adjacency too, with an empty child list -- so children_of()
        # returns () instead of raising KeyError.
        for tail in frontier - loaded_down:
            children[tail] = ()

    # --- REFERENCES: BFS levels from the seed ---
    ref_depth = spec.max_depth_per_edge[WalkEdge.REFERENCES]
    if ref_depth > 0:
        frontier = {seed_id}
        loaded_refs: Set[str] = set()
        for _ in range(ref_depth):
            to_query = sorted(frontier - loaded_refs)
            if not to_query:
                break
            level = await graph_read.get_outgoing_references_for(to_query)
            next_frontier = set()
            for unit_id, lookup in level.items():
                refs[unit_id] = lookup.target_ids
                loaded_refs.add(unit_id)
                next_frontier.update(lookup.target_ids)
            frontier = next_frontier
        for tail in frontier - loaded_refs:
            refs[tail] = ()

    return WalkCallables(
        parents_of=_make_parents_of(parents),
        children_of=_make_children_of(children),
        refs_of=_make_refs_of(refs),
    )


def _make_parents_of(
    parents: Mapping[str, Optional[str]],
) -> Callable[[str], Optional[str]]:
    def parents_of(unit_id: str) -> Optional[str]:
        return parents.get(unit_id)
    return parents_of


def _make_children_of(
    children: Mapping[str, Sequence[str]],
) -> Callable[[str], Sequence[str]]:
    def children_of(unit_id: str) -> Sequence[str]:
        return children.get(unit_id, ())
    return children_of


def _make_refs_of(
    refs: Mapping[str, Sequence[str]],
) -> Callable[[str], Sequence[str]]:
    def refs_of(unit_id: str) -> Sequence[str]:
        return refs.get(unit_id, ())
    return refs_of