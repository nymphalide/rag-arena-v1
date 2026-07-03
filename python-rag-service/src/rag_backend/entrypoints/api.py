"""FastAPI composition root.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag_backend.config.settings import settings
from rag_backend.runtime.container import Container
from rag_backend.runtime.lifespan import init_runtime, shutdown_runtime

logger = logging.getLogger(__name__)


# 1. Compose the container. One instance for this process; seeded into
#    `runtime/lifespan.py` during startup so adapters (api/dependencies.py,
#    operations) can reach it via get_container().
container = Container()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """FastAPI lifespan: seed runtime, bootstrap schemas, teardown.
    """
    logger.info("%s API starting.", settings.PROJECT_NAME)

    # STARTUP -- seed the runtime; eagerly init resources.
    await init_runtime(container)

    # Postgres schema bootstrap. Idempotent: create_schema only creates
    # missing tables. Logged-and-swallowed so a partially-degraded
    # backend does not abort startup.
    try:
        relational_schema = await container.relational_schema()
        await relational_schema.create_schema()
        logger.info("Postgres schema initialized.")
    except Exception as e:
        logger.warning("Postgres initialization failed: %s", e)

    # Neo4j constraint bootstrap. The constraints power MERGE-by-key
    # semantics in Neo4jRepository.upsert_payload(); without them,
    # ingestion silently creates duplicate nodes. Idempotent.
    try:
        graph_repository = await container.graph_repository()
        await graph_repository.setup_constraints()
        logger.info("Neo4j constraints verified.")
    except Exception as e:
        logger.warning("Neo4j initialization failed: %s", e)

    logger.info("Database: %s", settings.DATABASE_URL.split("@")[-1])
    logger.info("Vector store: %s:%s", settings.QDRANT_HOST, settings.QDRANT_PORT)

    yield  # APP IS RUNNING

    # SHUTDOWN -- tear down resource providers and clear the seeded slot.
    logger.info("API shutting down; closing database connection pools.")
    await shutdown_runtime()


# 2. FastAPI app, bound to the lifespan above.
app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)

# 3. Attach the container to the app for legacy access paths in routes.
#    New code should use `get_container()` from `runtime.lifespan` instead.
app.container = container  # type: ignore[attr-defined]


@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "service": settings.PROJECT_NAME,
    }