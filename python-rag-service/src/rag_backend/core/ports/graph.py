"""Role ports for the graph persistence subsystem.
"""
from typing import Mapping, Optional, Protocol, Sequence, Set

from rag_backend.core.models.graph_read import (
    ChildrenLookup,
    ConceptMentionsLookup,
    GraphSummary,
    OutgoingReferencesLookup,
    ParentLookup,
)
from rag_backend.core.rag.ingestion.graph_dto import GraphPayload


class GraphPort(Protocol):
    """The Neo4j repository's admin + write surface."""

    async def setup_constraints(self) -> None: ...
    async def count_nodes(self) -> int: ...
    async def get_all_lawunit_ids(self) -> Set[str]: ...
    async def wipe_all(self) -> None: ...
    async def upsert_payload(self, payload: GraphPayload, corpus_version: str) -> None: ...

    async def sweep_stale_lawunits(self, current_version: str) -> int: ...


class GraphReadPort(Protocol):

    async def get_part_of_parents_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, ParentLookup]:
        pass

    async def get_part_of_children_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, ChildrenLookup]:
        pass

    async def get_outgoing_references_for(
        self, unit_ids: Sequence[str]
    ) -> Mapping[str, OutgoingReferencesLookup]:
        pass

    async def get_lawunits_mentioning_surface_forms(
        self, surface_forms: Sequence[str]
    ) -> Mapping[str, ConceptMentionsLookup]:
        pass

    async def dump_graph_summary(
        self,
        node_label_filter: Optional[Sequence[str]] = None,
        edge_type_filter: Optional[Sequence[str]] = None,
    ) -> GraphSummary:
        pass