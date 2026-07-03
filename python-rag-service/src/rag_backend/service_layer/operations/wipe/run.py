"""Wipe operation: destructive total tear-down per store.
"""
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List


from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import (
    RelationalSchemaPort,
    UnitOfWorkPort,
)
from rag_backend.core.ports.vector import VectorStorePort

logger = logging.getLogger(__name__)


@dataclass
class WipePostgresOutcome:
    succeeded: bool = False
    error: str = ""


@dataclass
class WipeQdrantOutcome:
    deleted_record_count: int = 0
    deleted_collections: List[str] = field(default_factory=list)
    failed_collections: List[str] = field(default_factory=list)


@dataclass
class WipeNeo4jOutcome:
    succeeded: bool = False
    error: str = ""


@dataclass
class WipeAllOutcome:
    postgres: WipePostgresOutcome = field(default_factory=WipePostgresOutcome)
    qdrant: WipeQdrantOutcome = field(default_factory=WipeQdrantOutcome)
    neo4j: WipeNeo4jOutcome = field(default_factory=WipeNeo4jOutcome)


async def wipe_postgres(
    *,
    schema: RelationalSchemaPort,
) -> WipePostgresOutcome:
    outcome = WipePostgresOutcome()
    try:
        await schema.reset_schema()
        outcome.succeeded = True
        logger.info("wipe_postgres: every table dropped and recreated.")
    except Exception as e:
        outcome.error = str(e)
        logger.error(f"wipe_postgres failed: {e}")
    return outcome


async def wipe_qdrant(
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
) -> WipeQdrantOutcome:
    outcome = WipeQdrantOutcome()

    # 1. Records first.
    async with await uow_factory() as uow:
        outcome.deleted_record_count = await uow.cache_records.delete_all()
        await uow.commit()
    logger.info(f"wipe_qdrant: {outcome.deleted_record_count} cache records deleted.")

    # 2. Collections second.
    prefix_marker = f"{collection_prefix}__"
    all_collections = await vector_store.list_collections()
    app_collections = [c for c in all_collections if c.startswith(prefix_marker)]

    for name in app_collections:
        try:
            await vector_store.delete_collection(name)
            outcome.deleted_collections.append(name)
        except Exception as e:
            logger.error(f"wipe_qdrant: failed to delete collection '{name}': {e}")
            outcome.failed_collections.append(name)

    logger.info(
        f"wipe_qdrant: {len(outcome.deleted_collections)} collections deleted, "
        f"{len(outcome.failed_collections)} failed."
    )
    return outcome


async def wipe_neo4j(
    *,
    graph_repository: GraphPort,
) -> WipeNeo4jOutcome:
    outcome = WipeNeo4jOutcome()
    try:
        await graph_repository.wipe_all()
        outcome.succeeded = True
    except Exception as e:
        outcome.error = str(e)
        logger.error(f"wipe_neo4j failed: {e}")
    return outcome


async def wipe_all(
    *,
    schema: RelationalSchemaPort,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
    graph_repository: GraphPort,
) -> WipeAllOutcome:
    outcome = WipeAllOutcome()
    outcome.postgres = await wipe_postgres(schema=schema)
    outcome.qdrant = await wipe_qdrant(
        uow_factory=uow_factory,
        vector_store=vector_store,
        collection_prefix=collection_prefix,
    )
    outcome.neo4j = await wipe_neo4j(graph_repository=graph_repository)
    return outcome