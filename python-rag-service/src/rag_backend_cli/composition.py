"""CLI composition root.
"""
import asyncio
import sys
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import RelationalSchemaPort, UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.runtime.container import Container
from rag_backend.runtime.lifespan import init_runtime, shutdown_runtime

T = TypeVar("T")


@dataclass(frozen=True)
class CliDeps:
    """The dependency set an in-CLI operation may need, composed once.
    """

    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]]
    vector_store: VectorStorePort
    graph_repository: GraphPort
    relational_schema: RelationalSchemaPort
    collection_prefix: str


def _setup_windows_asyncio() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def run_with_deps(body: Callable[[CliDeps], Awaitable[T]]) -> T:
    _setup_windows_asyncio()

    async def _runner() -> T:
        container = Container()
        await init_runtime(container)
        try:
            deps = CliDeps(
                uow_factory=container.unit_of_work,
                vector_store=await container.vector_store(),
                graph_repository=await container.graph_repository(),
                relational_schema=await container.relational_schema(),
                collection_prefix= container.qdrant_collection_prefix(),
            )
            return await body(deps)
        finally:
            await shutdown_runtime()

    return asyncio.run(_runner())