# rag-tier: outer
from typing import ClassVar, List

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.retrieval_config import RetrieverConfig, SparseParams
from rag_backend.core.ports.inference import EmbeddingPort
from rag_backend.core.ports.vector import VectorReadPort
from rag_backend.core.rag.retrieval.retrievers._query_vector import to_query_vector
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    ProcessedQuery,
    ScoredCandidate,
)


class SparseRetriever:
    """Sparse-vector search against the content-side sparse slot.
    """

    KIND: ClassVar[str] = "sparse"

    def __init__(self, embedder: EmbeddingPort, vector_read: VectorReadPort) -> None:
        self._embedder = embedder
        self._vector_read = vector_read

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        params: SparseParams = retriever_config.params
        text = " ".join((processed_query.normalized, *processed_query.expansions))

        embedded = await self._embedder.embed(
            [text], params.profile, mode=EmbeddingMode.QUERY,
        )
        qv = to_query_vector(embedded[0], params.profile.output_kind)

        candidates = await self._vector_read.search(
            query_vector=qv,
            named_slot=params.profile.output_kind.value,
            payload_filter=PayloadFilter(vector_type="content"),
            top_k=retriever_config.top_n,
            collection_name=collection_name,
        )
        return list(candidates)[: retriever_config.top_n]
