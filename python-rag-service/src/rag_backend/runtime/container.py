"""
Inversion-of-Control composition root for the FastAPI process.
"""
import logging
from typing import AsyncIterator

from dependency_injector import containers, providers  # type: ignore
from neo4j import AsyncDriver, AsyncGraphDatabase  # type: ignore
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from rag_backend.config.settings import settings
from rag_backend.persistence.graph.neo4j_repository import Neo4jRepository
from rag_backend.persistence.relational.schema import PostgresRelationalSchema
from rag_backend.persistence.relational.unit_of_work import PostgresUnitOfWork
from rag_backend.persistence.vector.qdrant_vector_store import QdrantVectorStore
from rag_backend.providers.network.network_config import (
    BedrockConfig,
    NetworkConfig,
    OllamaConfig,
)
from rag_backend.providers.network.provider_gateway import ProviderGateway

logger = logging.getLogger(__name__)


# ==========================================
# RESOURCE GENERATORS (for graceful teardown)
# ==========================================

async def init_qdrant(host: str, port: int) -> AsyncIterator[AsyncQdrantClient]:
    """Manage the Qdrant connection lifecycle."""
    client = AsyncQdrantClient(host=host, port=port)
    yield client
    await client.close()
    logger.info("Qdrant connection closed via DI Container.")


async def init_neo4j(uri: str, user: str, password: str) -> AsyncIterator[AsyncDriver]:
    """Manage the Neo4j connection lifecycle."""
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    yield driver
    await driver.close()
    logger.info("Neo4j connection closed via DI Container.")


async def init_pg_engine(database_url: str) -> AsyncIterator:
    """Manage the raw SQLAlchemy engine lifecycle."""
    engine = create_async_engine(database_url, pool_pre_ping=True)
    yield engine
    await engine.dispose()
    logger.info("Postgres engine disposed via DI Container.")


async def init_pg_session_factory(engine) -> AsyncIterator[async_sessionmaker]:
    """Create a sessionmaker bound to the managed engine.

    Async-iterator shape (with no teardown body) so the provider can be
    declared as a Resource: a once-per-process sessionmaker, consistent
    with how the engine is managed.
    """
    yield async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def init_provider_gateway(
    network_config: NetworkConfig,
) -> AsyncIterator[ProviderGateway]:
    """Manage the network gateway lifecycle. Closes httpx adapter sockets on teardown."""
    gateway = ProviderGateway(network_config)
    yield gateway
    await gateway.shutdown()
    logger.info("ProviderGateway closed via DI Container.")


# ==========================================
# THE DECLARATIVE CONTAINER
# ==========================================

class Container(containers.DeclarativeContainer):
    """Base composition surface: infrastructure, persistence, network.
    """

    # 1. Infrastructure & Databases (Resources)
    qdrant_client = providers.Resource(
        init_qdrant,
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
    )

    neo4j_driver = providers.Resource(
        init_neo4j,
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.neo4j_password,
    )

    engine = providers.Resource(
        init_pg_engine,
        database_url=settings.DATABASE_URL,
    )

    pg_session_factory = providers.Resource(
        init_pg_session_factory,
        engine=engine,
    )

    # 2. Settings-derived value providers
    #
    # Built from settings HERE so service_layer / api never read
    # `settings` themselves (LAW-6).
    qdrant_collection_prefix = providers.Object(settings.QDRANT_COLLECTION_PREFIX)

    network_config = providers.Object(
        NetworkConfig(
            ollama=OllamaConfig(host=settings.OLLAMA_HOST),
            bedrock=(
                BedrockConfig(
                    region=settings.AWS_REGION,
                    access_key_id=settings.aws_access_key_id,
                    secret_access_key=settings.aws_secret_access_key,
                    session_token=settings.aws_session_token,
                )
                if settings.aws_access_key_id and settings.aws_secret_access_key
                else None
            ),
        )
    )

    # 3. Network gateway

    provider_gateway = providers.Resource(
        init_provider_gateway,
        network_config=network_config,
    )

    # 4. Persistence -- bound to core/ports contracts
    unit_of_work = providers.Factory(
        PostgresUnitOfWork,
        session_factory=pg_session_factory,
    )

    relational_schema = providers.Singleton(
        PostgresRelationalSchema,
        engine=engine,
    )

    vector_store = providers.Factory(QdrantVectorStore, client=qdrant_client)
    graph_repository = providers.Factory(Neo4jRepository, driver=neo4j_driver)