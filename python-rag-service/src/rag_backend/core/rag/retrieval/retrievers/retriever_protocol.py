# rag-tier: none
"""Composition contract for retrieval engines.
"""
from typing import ClassVar, List, Protocol

from rag_backend.core.models.retrieval_config import RetrieverConfig
from rag_backend.core.rag.retrieval.types import ProcessedQuery, ScoredCandidate


class RetrieverProtocol(Protocol):
    """Composition contract every retrieval engine satisfies."""

    KIND: ClassVar[str]

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        """Return up to ``retriever_config.top_n`` scored candidates."""
        ...