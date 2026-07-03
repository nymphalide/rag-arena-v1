"""Public API for the stats procedure unit.
"""
from typing import Awaitable, Callable

from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.stats.run import CacheRecordSummary, StatsReport, gather_stats

__all__ = ["CacheRecordSummary", "StatsReport", "submit_stats"]


async def submit_stats(
    check_sync: bool = False,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    graph_repository: GraphPort,
    collection_prefix: str,
) -> StatsReport:
    return await gather_stats(
        check_sync,
        uow_factory=uow_factory,
        vector_store=vector_store,
        graph_repository=graph_repository,
        collection_prefix=collection_prefix,
    )