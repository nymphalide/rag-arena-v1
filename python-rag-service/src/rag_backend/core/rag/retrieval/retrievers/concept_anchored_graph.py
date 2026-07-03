# rag-tier: outer
"""``ConceptAnchoredGraphRetriever`` -- concept-seed-walk-rank graph retrieval.
"""
import asyncio
from collections import defaultdict
from typing import ClassVar, Dict, List, Mapping, Sequence

from rag_backend.core.models.retrieval_config import (
    ConceptAnchoredGraphParams,
    RetrieverConfig,
)
from rag_backend.core.ports.graph import GraphReadPort
from rag_backend.core.rag.retrieval.exceptions import EmptyConceptsError
from rag_backend.core.rag.retrieval.types import ProcessedQuery, ScoredCandidate
from rag_backend.core.rag.walks.coordinator import Walks
from rag_backend.core.rag.walks.types import WalkSpec, WalkedUnit


class ConceptAnchoredGraphRetriever:
    """Concept-anchored graph retrieval.
    """

    KIND: ClassVar[str] = "concept_anchored_graph"

    def __init__(self, graph_read: GraphReadPort, walks: Walks) -> None:
        self._graph_read = graph_read
        self._walks = walks

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        del collection_name

        if not processed_query.concepts:
            raise EmptyConceptsError(query=processed_query.normalized)

        params: ConceptAnchoredGraphParams = retriever_config.params
        concept_seeds = await self._seed_from_concepts(processed_query.concepts)
        unique_seeds = self._unique_seeds_across_concepts(concept_seeds)
        walked_per_seed = await self._walk_from_seeds(unique_seeds, params.walk_spec)
        ranked = self._rank(concept_seeds, walked_per_seed)
        return ranked[: retriever_config.top_n]

    async def _seed_from_concepts(
        self, concepts: Sequence[str],
    ) -> Mapping[str, Sequence[str]]:
        """Resolve each concept's seed LawUnits via the MENTIONS edge.
        """
        lookup = await self._graph_read.get_lawunits_mentioning_surface_forms(
            list(concepts)
        )
        return {
            concept: mention.source_unit_ids
            for concept, mention in lookup.items()
            if mention.exists and mention.source_unit_ids
        }

    @staticmethod
    def _unique_seeds_across_concepts(
        concept_seeds: Mapping[str, Sequence[str]],
    ) -> List[str]:
        """Flatten concept seed lists into a unique, lex-sorted seed set.
        """
        unique: set = set()
        for seed_ids in concept_seeds.values():
            unique.update(seed_ids)
        return sorted(unique)

    async def _walk_from_seeds(
        self, seeds: Sequence[str], walk_spec: WalkSpec,
    ) -> Mapping[str, Sequence[WalkedUnit]]:
        """Walk from each seed; return ``{seed_id: walked_units}``."""
        if not seeds:
            return {}
        results = await asyncio.gather(*[
            self._walks.walk(seed_id=s, spec=walk_spec) for s in seeds
        ])
        return dict(zip(seeds, results))

    @staticmethod
    def _rank(
        concept_seeds: Mapping[str, Sequence[str]],
        walked_per_seed: Mapping[str, Sequence[WalkedUnit]],
    ) -> List[ScoredCandidate]:
        """Score walked units by constrained spreading activation from concept seeds.

        Each ``(concept, seed)`` pair is an active source; activation
        spreads along the walk's shortest paths and decays as
        ``1 / (1 + d)``:

            score(u) = Σ over concepts c
                       Σ over seeds s in c's seed list
                       1 / (1 + d(s, u))   when u ∈ walked_per_seed[s]

        The kernel ``1/(1+d)`` is parameter-free and defines the seed
        self-score (``d=0``) as ``1.0`` without a special case. Output
        is descending by score with lex-ascending ``unit_id`` tie-break,
        matching ``rrf_fuse``'s convention. See CORE-0007 for the full
        provenance, the rejected alternatives, and the seed-count-
        asymmetry trade-off on multi-concept reach.
        """
        scores: Dict[str, float] = defaultdict(float)
        for seed_ids in concept_seeds.values():
            for seed_id in seed_ids:
                for walked in walked_per_seed.get(seed_id, ()):
                    scores[walked.unit_id] += 1.0 / (1.0 + walked.distance)
        return [
            ScoredCandidate(unit_id=uid, score=s)
            for uid, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
