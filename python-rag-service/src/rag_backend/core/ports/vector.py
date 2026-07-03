"""Ports for the vector persistence subsystem (Qdrant).
"""
from typing import List, Literal, Optional, Protocol, Sequence, Set, Tuple

from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.pagination import Page
from rag_backend.core.models.vector_inspection import (
    VectorCollectionDescription,
    VectorPointSummary,
)
from rag_backend.core.rag.ingestion.enrichment_dto import (
    UnitContentEmbedding,
    UnitQuestionEmbeddings,
)
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    PrefetchSpec,
    QueryVector,
    ScoredCandidate,
)


class VectorStorePort(Protocol):
    """The Qdrant vector store's admin + write surface."""

    async def collection_exists(self, collection_name: str) -> bool: ...
    async def list_collections(self) -> List[str]: ...
    async def delete_collection(self, collection_name: str) -> None: ...
    async def initialize_collection(
        self, profiles: List[VectorStrategyConfig], collection_name: str
    ) -> None: ...
    async def upsert_content_points(
        self, embeddings: List[UnitContentEmbedding], collection_name: str
    ) -> None: ...
    async def upsert_question_points(
        self, embeddings: List[UnitQuestionEmbeddings], collection_name: str
    ) -> None: ...
    async def get_unit_ids_by_vector_type(
        self, collection_name: str
    ) -> Tuple[Set[str], Set[str]]: ...
    async def get_points_count(self, collection_name: str) -> Optional[int]: ...


class VectorReadPort(Protocol):
    """The Qdrant vector store's query-time read surface."""

    async def search(
        self,
        query_vector: QueryVector,
        named_slot: str,
        payload_filter: PayloadFilter,
        top_k: int,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        """Single-query search against one named vector slot.
        """
        ...

    async def hybrid_search(
        self,
        prefetch: Sequence[PrefetchSpec],
        fusion: Literal["rrf", "dbsf"],
        top_k: int,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        """Run a Qdrant native-hybrid query: prefetch lanes + server-side fusion.
        """
        ...

    async def scroll_points(
        self,
        collection_name: str,
        cursor: Optional[str],
        limit: int,
    ) -> Page[VectorPointSummary]:
        """Cursor-paginated scroll over the points of one collection.
        """
        ...

    async def describe_collection(
        self,
        collection_name: str,
    ) -> VectorCollectionDescription:
        """Header description for one collection.
        """
        ...