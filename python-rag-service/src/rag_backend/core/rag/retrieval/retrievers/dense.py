# rag-tier: outer
import asyncio
from typing import ClassVar, List

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.retrieval_config import DenseParams, RetrieverConfig
from rag_backend.core.ports.inference import EmbeddingPort
from rag_backend.core.ports.vector import VectorReadPort
from rag_backend.core.rag.retrieval.fusion import rrf_fuse
from rag_backend.core.rag.retrieval.retrievers._query_vector import to_query_vector
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    ProcessedQuery,
    ScoredCandidate,
)


class DenseRetriever:
    """Cosine search against the content-side dense (or single-vector) slot.
    """

    KIND: ClassVar[str] = "dense"

    def __init__(self, embedder: EmbeddingPort, vector_read: VectorReadPort) -> None:
        self._embedder = embedder
        self._vector_read = vector_read

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        params: DenseParams = retriever_config.params
        slot = params.profile.output_kind.value
        queries = [processed_query.normalized, *processed_query.expansions]

        embedded = await self._embedder.embed(
            queries, params.profile, mode=EmbeddingMode.QUERY,
        )
        query_vectors = [
            to_query_vector(e, params.profile.output_kind) for e in embedded
        ]
        child_runs = await asyncio.gather(*[
            self._vector_read.search(
                query_vector=qv,
                named_slot=slot,
                payload_filter=PayloadFilter(vector_type="content"),
                top_k=retriever_config.top_n,
                collection_name=collection_name,
            )
            for qv in query_vectors
        ])

        if len(child_runs) == 1:
            return list(child_runs[0])[: retriever_config.top_n]
        return list(
            rrf_fuse(child_runs, k=params.rrf_k).candidates
        )[: retriever_config.top_n]