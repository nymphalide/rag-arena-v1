# rag-tier: inner
"""Pure BFS leaves for graph walks.
"""
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Set

from rag_backend.core.rag.walks.exceptions import WalkTooLargeError
from rag_backend.core.rag.walks.types import WalkedUnit, WalkRole, WalkSpec


@dataclass(frozen=True)
class WalkCallables:
    parents_of: Callable[[str], Optional[str]]
    """For a unit id, return its PART_OF parent id, or None at the root."""

    children_of: Callable[[str], Sequence[str]]
    """For a unit id, return its PART_OF children ids (sorted, empty at leaves)."""

    refs_of: Callable[[str], Sequence[str]]
    """For a unit id, return its outgoing :REFERENCES target ids (sorted)."""


# ---------------------------------------------------------------------
# Direction-specific BFS leaves
# ---------------------------------------------------------------------


def _walk_ancestors(
    seed_id: str,
    parents_of: Callable[[str], Optional[str]],
    max_depth: int,
) -> List[WalkedUnit]:
    if max_depth <= 0:
        return []

    # Walk up, accumulating in parent-order (immediate parent first).
    chain: List[WalkedUnit] = []
    current = seed_id
    for distance in range(1, max_depth + 1):
        parent = parents_of(current)
        if parent is None:
            break
        chain.append(
            WalkedUnit(unit_id=parent, role=WalkRole.ANCESTOR, distance=distance)
        )
        current = parent

    # Reverse so outermost ancestor appears first.
    return list(reversed(chain))


def _walk_descendants(
    seed_id: str,
    children_of: Callable[[str], Sequence[str]],
    max_depth: int,
) -> List[WalkedUnit]:
    if max_depth <= 0:
        return []

    out: List[WalkedUnit] = []
    # (unit_id, distance) -- distance is the hops from seed.
    queue: deque = deque((child, 1) for child in children_of(seed_id))
    visited: Set[str] = {seed_id}

    while queue:
        current, distance = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        out.append(
            WalkedUnit(unit_id=current, role=WalkRole.DESCENDANT, distance=distance)
        )
        if distance < max_depth:
            for child in children_of(current):
                if child not in visited:
                    queue.append((child, distance + 1))

    return out


def _walk_outgoing_refs(
    seed_id: str,
    refs_of: Callable[[str], Sequence[str]],
    max_depth: int,
) -> List[WalkedUnit]:
    if max_depth <= 0:
        return []

    out: List[WalkedUnit] = []
    queue: deque = deque((ref, 1) for ref in refs_of(seed_id))
    visited: Set[str] = {seed_id}

    while queue:
        current, distance = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        out.append(
            WalkedUnit(unit_id=current, role=WalkRole.REFERENCE, distance=distance)
        )
        if distance < max_depth:
            for target in refs_of(current):
                if target not in visited:
                    queue.append((target, distance + 1))

    return out


# ---------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------


def _compose(
    parts: List[List[WalkedUnit]],
    seed_id: str,
    spec: WalkSpec,
) -> List[WalkedUnit]:
    seed_unit = WalkedUnit(unit_id=seed_id, role=WalkRole.SEED, distance=0)

    # Slot the seed between ancestors and the rest. parts[0] is
    # always the ancestor leaf's output (possibly empty).
    if parts:
        ancestors = parts[0]
        rest = parts[1:]
    else:
        ancestors = []
        rest = []

    sequence: List[WalkedUnit] = []
    sequence.extend(ancestors)
    sequence.append(seed_unit)
    for part in rest:
        sequence.extend(part)

    # Dedupe per spec.
    if spec.dedupe == "across_directions":
        deduped: List[WalkedUnit] = []
        seen: Set[str] = set()
        for unit in sequence:
            if unit.unit_id in seen:
                continue
            seen.add(unit.unit_id)
            deduped.append(unit)
        final = deduped
    elif spec.dedupe == "per_direction":
        final = sequence
    else:  # "none"
        final = sequence

    if len(final) > spec.max_units:
        raise WalkTooLargeError(
            seed_id=seed_id,
            walked_count=len(final),
            max_units=spec.max_units,
        )

    return final