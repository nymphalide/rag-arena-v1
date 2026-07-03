"""
Public API for the GC procedure unit.
"""
from typing import Awaitable, Callable

from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.gc.policy import GCPolicy
from rag_backend.service_layer.operations.gc.run import (
    EvictionOutcome,
    GCReport,
    evict_cache_record,
    run_gc,
)

__all__ = [
    "EvictionOutcome",
    "GCPolicy",
    "GCReport",
    "submit_evict_cache_record",
    "submit_gc",
]


async def submit_gc(
    policy: GCPolicy,
    dry_run: bool = True,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
) -> GCReport:
    return await run_gc(
        policy,
        dry_run,
        uow_factory=uow_factory,
        vector_store=vector_store,
        collection_prefix=collection_prefix,
    )


async def submit_evict_cache_record(
    cache_key: str,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
) -> EvictionOutcome:
    return await evict_cache_record(
        cache_key, uow_factory=uow_factory, vector_store=vector_store
    )