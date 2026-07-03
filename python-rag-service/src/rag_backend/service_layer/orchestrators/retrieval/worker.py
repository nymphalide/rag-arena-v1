"""Retrieval bundle composition (boot-time).
"""
from __future__ import annotations

import logging

from rag_backend.config.catalog.rerankers import load_reranker
from rag_backend.core.rag.retrieval.query_processing import (
    Normalizer,
    QueryConceptExtractor,
    SynonymExpander,
)
from rag_backend.core.rag.retrieval.reranker import CrossEncoderReranker
from rag_backend.core.rag.retrieval.retrievers.concept_anchored_graph import (
    ConceptAnchoredGraphRetriever,
)
from rag_backend.core.rag.retrieval.retrievers.dense import DenseRetriever
from rag_backend.core.rag.retrieval.retrievers.hybrid_rrf import HybridRRFRetriever
from rag_backend.core.rag.retrieval.retrievers.multivector import MultiVectorRetriever
from rag_backend.core.rag.retrieval.retrievers.native_hybrid import NativeHybridRetriever
from rag_backend.core.rag.retrieval.retrievers.quote import QuoteRetriever
from rag_backend.core.rag.retrieval.retrievers.sparse import SparseRetriever
from rag_backend.service_layer.orchestrators.retrieval.bundles import RetrievalBundle
from rag_backend.service_layer.orchestrators.retrieval.ontology_loader import (
    _load_ontology_impl,
)
from rag_backend.service_layer.orchestrators.retrieval.steps import (
    CacheRecordSteps,
    HydrationSteps,
    LabelsSteps,
    MetricsSteps,
    QueryProcessingSteps,
    RerankerSteps,
    RetrievalSteps,
)
from rag_backend.service_layer.orchestrators.retrieval.synonyms_loader import (
    _load_synonyms_impl,
)

from typing import Any, Protocol

class RetrievalContainer(Protocol):
    async def inference_service(self) -> Any: ...
    async def vector_store(self) -> Any: ...
    async def graph_repository(self) -> Any: ...
    async def walks(self) -> Any: ...
    @property
    def unit_of_work(self) -> Any: ...
    def qdrant_collection_prefix(self) -> Any: ...

logger = logging.getLogger(__name__)


_DEFAULT_JUDGE_RERANKER_NAME = "bge_reranker_v2_m3"


async def _compose_retrieval_bundle(
    container: RetrievalContainer,
) -> RetrievalBundle:
    # ---- 1. Boot-time data -------------------------------------------------
    synonyms = _load_synonyms_impl()
    ontology = _load_ontology_impl()

    # ---- 2. Resolve container ports + facades ------------------------------
    inference_service = await container.inference_service()
    vector_store = await container.vector_store()
    graph_repository = await container.graph_repository()
    walks = await container.walks()
    uow_factory = container.unit_of_work  # Factory provider; IS the factory.
    collection_prefix = container.qdrant_collection_prefix()  # value provider.

    # ---- 3. Query-processing engines ---------------------------------------
    query_processing = QueryProcessingSteps(
        normalizer=Normalizer(),
        synonym_expander=SynonymExpander(synonyms),
        concept_extractor=QueryConceptExtractor(
            extractor=inference_service,
            ontology=ontology,
        ),
    )

    # ---- 4. Retrievers + hybrid composite ----------------------------------
    primitive_retrievers = {
        "dense": DenseRetriever(inference_service, vector_store),
        "sparse": SparseRetriever(inference_service, vector_store),
        "multivector": MultiVectorRetriever(inference_service, vector_store),
        "native_hybrid": NativeHybridRetriever(inference_service, vector_store),
        "quote": QuoteRetriever(inference_service, vector_store),
        "concept_anchored_graph": ConceptAnchoredGraphRetriever(
            graph_repository, walks,
        ),
    }
    # The hybrid registry deliberately excludes "hybrid_rrf" -- second
    # line of defense on top of the HybridRRFParams validator (§1.4).
    hybrid = HybridRRFRetriever(retrievers=primitive_retrievers)
    all_retrievers = {**primitive_retrievers, "hybrid_rrf": hybrid}

    # ---- 5. Reranker engine ------------------------------------------------
    reranker_engine = CrossEncoderReranker(reranker_port=inference_service)

    # ---- 6. Step classes ---------------------------------------------------
    retrieval_steps = RetrievalSteps(retrievers=all_retrievers)
    reranker_steps = RerankerSteps(reranker=reranker_engine)
    hydration_steps = HydrationSteps(uow_factory=uow_factory)
    metrics_steps = MetricsSteps(
        reranker_port=inference_service,
        uow_factory=uow_factory,
        default_judge_profile=load_reranker(_DEFAULT_JUDGE_RERANKER_NAME),
    )
    cache_records_steps = CacheRecordSteps(uow_factory=uow_factory)
    labels_steps = LabelsSteps(uow_factory=uow_factory)

    logger.info(
        "Retrieval bundle composed: %d retrievers (incl. hybrid), "
        "judge profile=%r, collection_prefix=%r.",
        len(all_retrievers),
        _DEFAULT_JUDGE_RERANKER_NAME,
        collection_prefix,
    )

    return RetrievalBundle(
        query_processing=query_processing,
        retrieval=retrieval_steps,
        reranker=reranker_steps,
        hydration=hydration_steps,
        metrics=metrics_steps,
        cache_records=cache_records_steps,
        labels=labels_steps,
        collection_name_prefix=collection_prefix,
    )
