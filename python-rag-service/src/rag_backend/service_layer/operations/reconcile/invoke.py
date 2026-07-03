"""Public API for the reconcile procedure unit.
"""
from typing import Awaitable, Callable, Optional

from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.reconcile.run import ReconcileReport, run_reconcile

__all__ = ["ReconcileReport", "submit_reconcile"]


async def submit_reconcile(
    cache_key: Optional[str] = None,
    auto_fix: bool = False,
    evict_instead: bool = False,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    graph_repository: GraphPort,
) -> ReconcileReport:
    """Detect drift on one cache record; optionally repair or evict.
    """
    return await run_reconcile(
        cache_key,
        auto_fix,
        evict_instead,
        uow_factory=uow_factory,
        vector_store=vector_store,
        graph_repository=graph_repository,
    )