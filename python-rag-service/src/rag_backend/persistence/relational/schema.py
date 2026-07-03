"""
Schema-level (DDL) control of the relational store.
"""
import logging

from sqlalchemy.ext.asyncio import AsyncEngine

from rag_backend.persistence.relational.session import Base

logger = logging.getLogger(__name__)


class PostgresRelationalSchema:

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def reset_schema(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
        logger.info("PostgresRelationalSchema: every table dropped and recreated.")

    async def create_schema(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("PostgresRelationalSchema: schema created/verified.")
