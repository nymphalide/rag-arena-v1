# rag-tier: outer
from typing import ClassVar, List

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.retrieval_config import QuoteParams, RetrieverConfig
from rag_backend.core.ports.inference import EmbeddingPort
from rag_backend.core.ports.vector import VectorReadPort
from rag_backend.core.rag.retrieval.fusion import aggregate_by_unit_id
from rag_backend.core.rag.retrieval.retrievers._query_vector import to_query_vector
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    ProcessedQuery,
    ScoredCandidate,
)


class QuoteRetriever:
    """Match the query against ingest-time hypothetical QuOTE questions.
    """

    KIND: ClassVar[str] = "quote"

    def __init__(self, embedder: EmbeddingPort, vector_read: VectorReadPort) -> None:
        self._embedder = embedder
        self._vector_read = vector_read

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        params: QuoteParams = retriever_config.params
        embedded = await self._embedder.embed(
            [processed_query.normalized], params.profile, mode=EmbeddingMode.QUERY,
        )
        qv = to_query_vector(embedded[0], params.profile.output_kind)

        overfetch = retriever_config.top_n * params.top_n_multiplier
        candidates = await self._vector_read.search(
            query_vector=qv,
            named_slot=params.profile.output_kind.value,
            payload_filter=PayloadFilter(vector_type="question"),
            top_k=overfetch,
            collection_name=collection_name,
        )
        return aggregate_by_unit_id(candidates, "max")[: retriever_config.top_n]
