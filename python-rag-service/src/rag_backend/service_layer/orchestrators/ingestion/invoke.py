"""Driving port for the ingestion stage.
"""
from contextlib import asynccontextmanager
from typing import AsyncIterator, List, Tuple

from dbos import DBOSClient, EnqueueOptions  # type: ignore

from rag_backend.config.settings import settings
from rag_backend.core.models.run_config import (
    GraphConfig,
    LawunitConfig,
    RunConfig,
    SharedConfig,
    VectorConfig,
)
from rag_backend.service_layer.orchestrators.ingestion.payloads import encode_config


_QUEUE_NAME = "workload"

_WF_INGEST_LAWUNITS = "ingest_lawunits"
_WF_INGEST_VECTORS = "ingest_vectors"
_WF_UPSERT_VECTORS_BY_NAME = "upsert_vectors_by_name"
_WF_INGEST_GRAPH = "ingest_graph"
_WF_FULL_INGEST = "full_ingest"


@asynccontextmanager
async def _client() -> AsyncIterator[DBOSClient]:
    """Construct a DBOSClient for the duration of one submit call."""
    client = DBOSClient(system_database_url=settings.DBOS_SYSTEM_DATABASE_URL)
    try:
        yield client
    finally:
        client.destroy()


def _options(workflow_name: str) -> EnqueueOptions:
    """Build EnqueueOptions targeting the workload queue."""
    return {
        "workflow_name": workflow_name,
        "queue_name": _QUEUE_NAME,
    }


async def submit_lawunit_ingest(
    config: LawunitConfig,
) -> Tuple[str, List[str]]:
    """Enqueue `ingest_lawunits`, await its result.
    """
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_INGEST_LAWUNITS), encode_config(config)
        )
        return await handle.get_result()


async def submit_vector_ingest(
    config: VectorConfig,
    unit_ids: List[str],
    shared: SharedConfig,
) -> None:
    """Enqueue `ingest_vectors` for a list of unit IDs, await its result.
    """
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_INGEST_VECTORS),
            encode_config(config),
            unit_ids,
            encode_config(shared),
        )
        await handle.get_result()


async def submit_vector_upsert_by_name(
    config: VectorConfig,
    unit_ids: List[str],
    collection_name: str,
    shared: SharedConfig,
) -> None:
    """Enqueue `upsert_vectors_by_name` to repair an existing collection.
    """
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_UPSERT_VECTORS_BY_NAME),
            encode_config(config),
            unit_ids,
            collection_name,
            encode_config(shared),
        )
        await handle.get_result()


async def submit_graph_ingest(
    config: GraphConfig,
    unit_ids: List[str],
    shared: SharedConfig,
) -> None:
    """Enqueue `ingest_graph` for a list of unit IDs, await its result."""
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_INGEST_GRAPH),
            encode_config(config),
            unit_ids,
            encode_config(shared),
        )
        await handle.get_result()


async def submit_full_ingest(config: RunConfig) -> None:
    """Enqueue `full_ingest` (lawunits → graph → vectors), await its result.
    """
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_FULL_INGEST),
            encode_config(config),
        )
        await handle.get_result()