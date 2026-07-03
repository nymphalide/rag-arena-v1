"""Driving port for the retrieval stage.
"""
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, cast

from dbos import DBOSClient, EnqueueOptions  # type: ignore

from rag_backend.config.settings import settings
from rag_backend.core.models.retrieval_config import (
    CrossCardMetricsConfig,
    RetrievalConfig,
)
from rag_backend.core.rag.retrieval.types import CrossCardMetrics, RunCard
from rag_backend.service_layer.orchestrators.retrieval.payloads import encode_config


_QUEUE_NAME = "workload"

_WF_RETRIEVE_DENSE = "retrieve_dense"
_WF_RETRIEVE_SPARSE = "retrieve_sparse"
_WF_RETRIEVE_MULTIVECTOR = "retrieve_multivector"
_WF_RETRIEVE_NATIVE_HYBRID = "retrieve_native_hybrid"
_WF_RETRIEVE_QUOTE = "retrieve_quote"
_WF_RETRIEVE_CONCEPT_ANCHORED_GRAPH = "retrieve_concept_anchored_graph"
_WF_RETRIEVE_HYBRID_RRF = "retrieve_hybrid_rrf"
_WF_COMPUTE_CROSS_METRICS = "compute_cross_metrics"


# Recipe-kind → workflow-name dispatch. Single home; the engine-
# boundary check (kind not in this map) raises with a clear name.
_WF_BY_RECIPE: Dict[str, str] = {
    "dense": _WF_RETRIEVE_DENSE,
    "sparse": _WF_RETRIEVE_SPARSE,
    "multivector": _WF_RETRIEVE_MULTIVECTOR,
    "native_hybrid": _WF_RETRIEVE_NATIVE_HYBRID,
    "quote": _WF_RETRIEVE_QUOTE,
    "concept_anchored_graph": _WF_RETRIEVE_CONCEPT_ANCHORED_GRAPH,
    "hybrid_rrf": _WF_RETRIEVE_HYBRID_RRF,
}


# =============================================================================
# Client lifecycle
# =============================================================================


@asynccontextmanager
async def _client() -> AsyncIterator[DBOSClient]:
    client = DBOSClient(system_database_url=settings.DBOS_SYSTEM_DATABASE_URL)
    try:
        yield client
    finally:
        client.destroy()


def _options(workflow_name: str) -> EnqueueOptions:
    return cast(EnqueueOptions, {
        "workflow_name": workflow_name,
        "queue_name": _QUEUE_NAME,
    })


# =============================================================================
# Submit -- the engine-boundary dispatchers (LAW-12.a exempt)
# =============================================================================


async def submit_retrieve(
    config: RetrievalConfig,
    query: str,
    target_unit_id: Optional[str] = None,
) -> Tuple[str, RunCard]:
    kind = config.retriever.params.kind
    workflow_name = _WF_BY_RECIPE.get(kind)
    if workflow_name is None:
        raise ValueError(
            f"submit_retrieve: no workflow registered for recipe "
            f"kind={kind!r}. Known: {sorted(_WF_BY_RECIPE)}."
        )

    async with _client() as client:
        handle = await client.enqueue_async(
            _options(workflow_name),
            encode_config(config),
            query,
            target_unit_id,
        )
        workflow_id = handle.get_workflow_id()
        result = await handle.get_result()
        # DBOS pickles return values; the result is already a RunCard.
        # Defensive model_validate handles a future JSON-serialised
        # variant transparently.
        card = (
            result
            if isinstance(result, RunCard)
            else RunCard.model_validate(result)
        )
        return workflow_id, card


async def submit_compute_cross_metrics(
    workflow_ids: List[str],
    cross_config: CrossCardMetricsConfig,
) -> Tuple[str, CrossCardMetrics]:
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_COMPUTE_CROSS_METRICS),
            list(workflow_ids),
            encode_config(cross_config),
        )
        workflow_id = handle.get_workflow_id()
        result = await handle.get_result()
        metrics = (
            result
            if isinstance(result, CrossCardMetrics)
            else CrossCardMetrics.model_validate(result)
        )
        return workflow_id, metrics


# =============================================================================
# Fetch -- producer-side lookup of completed workflows
# =============================================================================


async def fetch_run_card(workflow_id: str) -> RunCard:
    async with _client() as client:
        handle = await client.retrieve_workflow_async(workflow_id)
        result = await handle.get_result()
        return (
            result
            if isinstance(result, RunCard)
            else RunCard.model_validate(result)
        )
