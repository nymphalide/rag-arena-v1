"""Public API for the wipe procedure unit.
"""
from typing import Awaitable, Callable

from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import RelationalSchemaPort, UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.wipe.run import (
    WipeAllOutcome,
    WipeNeo4jOutcome,
    WipePostgresOutcome,
    WipeQdrantOutcome,
    wipe_all,
    wipe_neo4j,
    wipe_postgres,
    wipe_qdrant,
)

__all__ = [
    "WipeAllOutcome",
    "WipeNeo4jOutcome",
    "WipePostgresOutcome",
    "WipeQdrantOutcome",
    "submit_wipe_all",
    "submit_wipe_neo4j",
    "submit_wipe_postgres",
    "submit_wipe_qdrant",
]


async def submit_wipe_postgres(
    *,
    schema: RelationalSchemaPort,
) -> WipePostgresOutcome:
    """Drop and recreate every Postgres table."""
    return await wipe_postgres(schema=schema)


async def submit_wipe_qdrant(
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
) -> WipeQdrantOutcome:
    """Delete every rag_backend-prefixed Qdrant collection and every cache record row."""
    return await wipe_qdrant(
        uow_factory=uow_factory,
        vector_store=vector_store,
        collection_prefix=collection_prefix,
    )


async def submit_wipe_neo4j(
    *,
    graph_repository: GraphPort,
) -> WipeNeo4jOutcome:
    """DETACH DELETE every node in the graph."""
    return await wipe_neo4j(graph_repository=graph_repository)


async def submit_wipe_all(
    *,
    schema: RelationalSchemaPort,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
    graph_repository: GraphPort,
) -> WipeAllOutcome:
    """Compose wipe_postgres + wipe_qdrant + wipe_neo4j."""
    return await wipe_all(
        schema=schema,
        uow_factory=uow_factory,
        vector_store=vector_store,
        collection_prefix=collection_prefix,
        graph_repository=graph_repository,
    )