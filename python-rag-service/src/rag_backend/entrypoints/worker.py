"""DBOS worker composition root.
"""
import asyncio
import logging
import signal
from typing import cast

from dbos import DBOSConfig, Queue # type: ignore

from rag_backend.config.settings import settings
from rag_backend.config.catalog.rerankers import load_reranker
from rag_backend.core.rag.generation.context_expander import ContextExpander
from rag_backend.core.rag.generation.generator import Generator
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
from rag_backend.runtime.lifespan import init_runtime, shutdown_runtime
from rag_backend.runtime.local_compute import LocalComputeContainer
from rag_backend.service_layer.orchestrators.bundle import WorkerBundle, bind_all
from rag_backend.service_layer.orchestrators.engine import destroy_dbos, launch_dbos
from rag_backend.service_layer.orchestrators.generation.bundles import GenerationBundle
from rag_backend.service_layer.orchestrators.generation.steps import GenerationSteps
from rag_backend.service_layer.orchestrators.inference_lifecycle.bundle import (
    InferenceLifecycleBundle,
)
from rag_backend.service_layer.orchestrators.inference_lifecycle.steps import (
    InferenceLifecycleSteps,
)
from rag_backend.service_layer.orchestrators.ingestion.bundle import IngestionBundle
from rag_backend.service_layer.orchestrators.ingestion.steps import (
    GraphSteps,
    LawunitSteps,
    VectorSteps,
)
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

logger = logging.getLogger(__name__)


_DBOS_SHUTDOWN_GRACE_SECONDS = 30


_QUEUE_NAME = "workload"
_WORKLOAD_QUEUE = Queue(_QUEUE_NAME, concurrency=1)


async def _bootstrap_schemas(container: LocalComputeContainer) -> None:
    try:
        relational_schema = await container.relational_schema()
        await relational_schema.create_schema()
        logger.info("Postgres schema initialized (worker).")
    except Exception as e:
        logger.warning("Postgres initialization failed (worker): %s", e)

    try:
        graph_repository = await container.graph_repository()
        await graph_repository.setup_constraints()
        logger.info("Neo4j constraints verified (worker).")
    except Exception as e:
        logger.warning("Neo4j initialization failed (worker): %s", e)



_DEFAULT_JUDGE_RERANKER_NAME = "bge_reranker_v2_m3"


async def _compose_retrieval_bundle(
    container: LocalComputeContainer,
) -> RetrievalBundle:
    """Retrieval bundle composition (boot-time, composition-root work)."""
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


async def _compose_generation_bundle(
    container: LocalComputeContainer,
) -> GenerationBundle:
    """Generation bundle composition (boot-time, composition-root work)."""
    # ---- 1. Resolve container ports + facades ------------------------------
    inference_service = await container.inference_service()
    walks = await container.walks()
    uow_factory = container.unit_of_work  # Factory provider; IS the factory.

    # ---- 2. Domain engines -------------------------------------------------
    context_expander = ContextExpander(walks=walks)
    # InferenceService structurally satisfies GenerationPort -- one
    # of its five role-port surfaces (CORE-0002 / ports.inference).
    generator = Generator(generation_port=inference_service)

    # ---- 3. Step class -----------------------------------------------------
    generation_steps = GenerationSteps(
        context_expander=context_expander,
        generator=generator,
        uow_factory=uow_factory,
    )

    logger.info(
        "Generation bundle composed: context_expander=%s, generator=%s.",
        type(context_expander).__name__,
        type(generator).__name__,
    )

    return GenerationBundle(generation=generation_steps)


async def _compose_worker_bundle(container: LocalComputeContainer) -> WorkerBundle:
    # Persistence + facades + ingestion-only operations.
    uow_factory = container.unit_of_work
    vector_store = await container.vector_store()
    graph_repository = await container.graph_repository()
    enricher = await container.enricher()
    reference_extractor = container.reference_extractor()
    inference_service = await container.inference_service()
    ner_gateway = await container.ner_gateway()
    walks = await container.walks()
    late_chunker = await container.late_chunker()
    collection_prefix = container.qdrant_collection_prefix()

    # Step classes -- DBOSConfiguredInstance.__init__ registers each
    # instance with the DBOS global registry under its config_name.
    lawunits = LawunitSteps(uow_factory=uow_factory)
    vectors = VectorSteps(
        uow_factory=uow_factory,
        vector_store=vector_store,
        enricher=enricher,
        walks=walks,
        late_chunker=late_chunker,
    )
    # GraphSteps takes two narrow role views of inference_service:
    # ExtractionPort for NER, EmbeddingPort for concept resolution.
    graph = GraphSteps(
        reference_extractor=reference_extractor,
        extractor=inference_service,
        embedder=inference_service,
        graph_repository=graph_repository,
    )
    lifecycle = InferenceLifecycleSteps(
        inference=inference_service,
        ner_cache_key=ner_gateway.cache_key,
    )

    # Retrieval stage -- composed in its own module (see docstring).
    retrieval_bundle = await _compose_retrieval_bundle(container)

    generation_bundle = await _compose_generation_bundle(container)

    return WorkerBundle(
        ingestion=IngestionBundle(
            lawunits=lawunits,
            vectors=vectors,
            graph=graph,
            collection_name_prefix=collection_prefix,
        ),
        inference_lifecycle=InferenceLifecycleBundle(lifecycle=lifecycle),
        retrieval=retrieval_bundle,
        generation=generation_bundle,
    )


def _build_dbos_config() -> DBOSConfig:
    return cast(DBOSConfig, {
        "name": settings.PROJECT_NAME,
        "system_database_url": settings.DBOS_SYSTEM_DATABASE_URL,
    })


# =============================================================================
# Serve / shutdown
# =============================================================================


async def _serve(stop_event: asyncio.Event) -> None:
    logger.info("%s worker starting on %s.", settings.PROJECT_NAME, settings.device.value.upper())

    container = LocalComputeContainer()

    # 1. Seed the runtime; eagerly init resources.
    await init_runtime(container)

    try:
        # 2. Schema bootstrap (incl. query_target_labels).
        await _bootstrap_schemas(container)

        # 3. Resolve adapters, instantiate step classes, compose bundles.
        worker_bundle = await _compose_worker_bundle(container)

        # 4. Bind. Loads each stage's workflows.py (runs @DBOS.workflow
        #    decorators) and sets the per-stage `_bundle` slot.
        bind_all(worker_bundle)

        # 5. Configure + launch DBOS. Engine picks up the queue declared
        #    at module scope above and starts dequeuing.
        launch_dbos(_build_dbos_config())
        logger.info("DBOS launched; worker ready, listening on the %r queue.", _QUEUE_NAME)

        # 6. Park.
        await stop_event.wait()
    finally:
        # 7. Shutdown -- ordered: engine first (graceful workflow
        #    cancellation), then runtime (resource teardown). If
        #    launch_dbos was never reached, destroy_dbos is a no-op
        #    against an uninitialized engine; we still call
        #    shutdown_runtime so connection pools close cleanly.
        logger.info("Worker shutting down; tearing DBOS down (grace=%ss).",
                    _DBOS_SHUTDOWN_GRACE_SECONDS)
        try:
            destroy_dbos(workflow_completion_timeout_sec=_DBOS_SHUTDOWN_GRACE_SECONDS)
        except Exception as exc:
            logger.warning("destroy_dbos raised during shutdown: %s", exc)
        await shutdown_runtime()
        logger.info("Worker shutdown complete.")


# =============================================================================
# Entrypoint
# =============================================================================


def main() -> None:
    """Entrypoint: `python -m rag_backend.entrypoints.worker`."""
    logging.basicConfig(level=logging.INFO)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    stop_event = asyncio.Event()

    def _request_stop() -> None:
        loop.call_soon_threadsafe(stop_event.set)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            # Signal handlers may be unavailable on Windows or when the
            # process isn't on the main thread; the worker still exits
            # on KeyboardInterrupt through asyncio's default handling.
            pass

    try:
        loop.run_until_complete(_serve(stop_event))
    finally:
        loop.close()


if __name__ == "__main__":
    main()