# rag-tier: outer
import logging
from typing import Dict, List, Mapping, Sequence, Tuple

from rag_backend.core.models.law_unit import LawUnitResponse
from rag_backend.core.rag.generation.types import ChunkWithNeighbours
from rag_backend.core.rag.retrieval.types import RetrievedChunk
from rag_backend.core.rag.walks.coordinator import Walks
from rag_backend.core.rag.walks.types import WalkRole, WalkSpec

logger = logging.getLogger(__name__)


AncestorIds = Sequence[str]
ReferenceIds = Sequence[str]
NeighbourPlan = Mapping[str, Tuple[AncestorIds, ReferenceIds]]


class ContextExpander:
    """Per-chunk neighbourhood resolver for the generation stage."""

    def __init__(self, walks: Walks) -> None:
        """Bind the walks engine.
        """
        self._walks = walks

    async def neighbour_ids(
        self,
        seed_chunks: Sequence[RetrievedChunk],
        spec: WalkSpec,
    ) -> NeighbourPlan:
        """For each seed chunk, resolve its ``(ancestors, references)`` ids.
        """
        plan: Dict[str, Tuple[AncestorIds, ReferenceIds]] = {}
        for chunk in seed_chunks:
            walked = await self._walks.walk(seed_id=chunk.unit_id, spec=spec)
            ancestors: List[str] = []
            references: List[str] = []
            for unit in walked:
                if unit.role is WalkRole.ANCESTOR:
                    ancestors.append(unit.unit_id)
                elif unit.role is WalkRole.REFERENCE:
                    references.append(unit.unit_id)
            plan[chunk.unit_id] = (tuple(ancestors), tuple(references))
        return plan

    @staticmethod
    def assemble(
        seed_chunks: Sequence[RetrievedChunk],
        plan: NeighbourPlan,
        units_by_id: Mapping[str, LawUnitResponse],
    ) -> List[ChunkWithNeighbours]:
        out: List[ChunkWithNeighbours] = []
        missing: List[str] = []
        for chunk in seed_chunks:
            ancestor_ids, reference_ids = plan.get(chunk.unit_id, ((), ()))

            ancestors: List[LawUnitResponse] = []
            for aid in ancestor_ids:
                row = units_by_id.get(aid)
                if row is None:
                    missing.append(aid)
                    continue
                ancestors.append(row)

            references: List[LawUnitResponse] = []
            for rid in reference_ids:
                row = units_by_id.get(rid)
                if row is None:
                    missing.append(rid)
                    continue
                references.append(row)

            out.append(
                ChunkWithNeighbours(
                    chunk=chunk,
                    ancestors=tuple(ancestors),
                    references=tuple(references),
                )
            )

        if missing:
            logger.warning(
                "assemble: %d neighbour id(s) had no hydrated unit "
                "(dropped from the rendered context): %s",
                len(missing), missing[:10],  # cap log noise
            )

        return out