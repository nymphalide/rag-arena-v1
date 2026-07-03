# rag-tier: outer
from typing import ClassVar, List

from rag_backend.core.models.inference.enums import EmbeddingMode, VectorOutputKind
from rag_backend.core.models.retrieval_config import (
    NativeHybridParams,
    RetrieverConfig,
)
from rag_backend.core.ports.inference import EmbeddingPort
from rag_backend.core.ports.vector import VectorReadPort
from rag_backend.core.rag.retrieval.retrievers._query_vector import to_query_vector
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    PrefetchSpec,
    ProcessedQuery,
    ScoredCandidate,
)


class NativeHybridRetriever:

    KIND: ClassVar[str] = "native_hybrid"

    def __init__(self, embedder: EmbeddingPort, vector_read: VectorReadPort) -> None:
        self._embedder = embedder
        self._vector_read = vector_read

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        params: NativeHybridParams = retriever_config.params
        sparse_text = " ".join(
            (processed_query.normalized, *processed_query.expansions)
        )

        prefetch: List[PrefetchSpec] = []
        for profile in params.profiles:
            text = (
                sparse_text
                if profile.output_kind == VectorOutputKind.SPARSE
                else processed_query.normalized
            )
            embedded = await self._embedder.embed(
                [text], profile, mode=EmbeddingMode.QUERY,
            )
            prefetch.append(PrefetchSpec(
                query_vector=to_query_vector(embedded[0], profile.output_kind),
                named_slot=profile.output_kind.value,
                payload_filter=PayloadFilter(vector_type="content"),
                limit=retriever_config.top_n,
            ))

        fused = await self._vector_read.hybrid_search(
            prefetch=prefetch,
            fusion=params.fusion,
            top_k=retriever_config.top_n,
            collection_name=collection_name,
        )
        return list(fused)[: retriever_config.top_n]
