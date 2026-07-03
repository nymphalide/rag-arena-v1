"""Driving port for the generation stage.
"""
from contextlib import asynccontextmanager
from typing import AsyncIterator, Tuple, cast

from dbos import DBOSClient, EnqueueOptions  # type: ignore

from rag_backend.config.settings import settings
from rag_backend.core.rag.generation.types import GenerationConfig, GenerationResult
from rag_backend.service_layer.orchestrators.generation.payloads import encode_config


_QUEUE_NAME = "workload"

_WF_GENERATE = "generate"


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
    """Build EnqueueOptions targeting the workload queue."""
    return cast(EnqueueOptions, {
        "workflow_name": workflow_name,
        "queue_name": _QUEUE_NAME,
    })


# =============================================================================
# Submit -- the engine-boundary dispatcher (LAW-12.a exempt)
# =============================================================================


async def submit_generate(
    config: GenerationConfig,
) -> Tuple[str, GenerationResult]:
    async with _client() as client:
        handle = await client.enqueue_async(
            _options(_WF_GENERATE),
            encode_config(config),
        )
        workflow_id = handle.get_workflow_id()
        result = await handle.get_result()
        # DBOS pickles return values; the result is already a
        # GenerationResult. Defensive model_validate handles a
        # future JSON-serialised variant transparently.
        gen_result = (
            result
            if isinstance(result, GenerationResult)
            else GenerationResult.model_validate(result)
        )
        return workflow_id, gen_result


# =============================================================================
# Fetch -- producer-side lookup of completed workflows
# =============================================================================


async def fetch_generation_result(workflow_id: str) -> GenerationResult:
    """Retrieve a completed ``generate`` workflow's result by id.

    The producer-side analog of the in-worker
    ``GenerationSteps.fetch_source_run_card``. Used by the inspection
    UI (Phase 5) to re-resolve a generation result without re-running
    it. The CLI runs outside a DBOS-launched process, so the lookup
    goes through ``DBOSClient`` -- not ``DBOS.retrieve_workflow``,
    which is reserved for code that already executes inside a
    launched DBOS process (workflow bodies and step bodies).
    """
    async with _client() as client:
        handle = await client.retrieve_workflow_async(workflow_id)
        result = await handle.get_result()
        return (
            result
            if isinstance(result, GenerationResult)
            else GenerationResult.model_validate(result)
        )
