# rag-tier: outer
import asyncio
from typing import ClassVar, Mapping

from rag_backend.core.models.retrieval_config import HybridRRFParams, RetrieverConfig
from rag_backend.core.rag.retrieval.fusion import rrf_fuse
from rag_backend.core.rag.retrieval.retrievers.retriever_protocol import (
    RetrieverProtocol,
)
from rag_backend.core.rag.retrieval.types import (
    FusionProvenance,
    FusionResult,
    ProcessedQuery,
)


class HybridRRFRetriever:
    """RRF composite over a registry of sibling retrievers, returning fused
    candidates with per-arm provenance.
    """

    KIND: ClassVar[str] = "hybrid_rrf"

    def __init__(self, retrievers: Mapping[str, RetrieverProtocol]) -> None:
        for key, retriever in retrievers.items():
            declared = getattr(retriever, "KIND", None)
            if declared != key:
                raise ValueError(
                    f"HybridRRFRetriever registry mismatch: key {key!r} "
                    f"is filed against a retriever whose KIND is {declared!r}."
                )
        self._retrievers = dict(retrievers)

    async def retrieve(
        self,
        processed_query: ProcessedQuery,
        retriever_config: RetrieverConfig,
        collection_name: str,
    ) -> FusionResult:
        params: HybridRRFParams = retriever_config.params
        child_cfgs = [
            child.model_copy(update={
                "top_n": retriever_config.top_n,
                "top_k": retriever_config.top_k,
            })
            for child in params.children
        ]
        child_runs = await asyncio.gather(*[
            self._retrievers[c.params.kind].retrieve(
                processed_query, c, collection_name,
            )
            for c in child_cfgs
        ])
        arm_names = [c.recipe_name for c in child_cfgs]
        result = rrf_fuse(child_runs, k=params.k, arm_names=arm_names)

        kept = list(result.candidates)[: retriever_config.top_n]
        kept_ids = {c.unit_id for c in kept}
        return FusionResult(
            candidates=kept,
            provenance=FusionProvenance(
                arms=result.provenance.arms,
                per_chunk_contributions={
                    uid: contribs
                    for uid, contribs
                    in result.provenance.per_chunk_contributions.items()
                    if uid in kept_ids
                },
            ),
        )