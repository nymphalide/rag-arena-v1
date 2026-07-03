# rag-tier: outer
from typing import List, Sequence

from rag_backend.core.models.inference.profiles import InProcessRerankerProfile
from rag_backend.core.ports.inference import RerankerPort
from rag_backend.core.rag.retrieval.types import RetrievedChunk


class CrossEncoderReranker:
    """Rescore hydrated chunks under a cross-encoder; reorder by logit.
    """

    def __init__(self, reranker_port: RerankerPort) -> None:
        self._reranker = reranker_port

    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        profile: InProcessRerankerProfile,
    ) -> List[RetrievedChunk]:
        if not chunks:
            return []
        scores = await self._reranker.rerank(
            query=query,
            candidates=[c.content for c in chunks],
            profile=profile,
        )
        paired = sorted(
            zip(chunks, scores),
            key=lambda pair: (-pair[1], pair[0].unit_id),
        )
        return [chunk.model_copy(update={"score": s}) for chunk, s in paired]