"""PostgresUnitOfWork -- the relational transaction boundary (ADR-0003)."""
from types import TracebackType
from typing import Optional, Type

from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_backend.persistence.relational.cache_record_repository import CacheRecordRepository
from rag_backend.persistence.relational.labels_repository import LabelsRepository
from rag_backend.persistence.relational.law_unit_repository import LawUnitRepository


class PostgresUnitOfWork:

    def __init__(self, session_factory: async_sessionmaker) -> None:
        self._session_factory = session_factory

    async def __aenter__(self) -> "PostgresUnitOfWork":
        self._session = self._session_factory()
        self.law_units = LawUnitRepository(self._session)
        self.cache_records = CacheRecordRepository(self._session)
        self.labels = LabelsRepository(self._session)
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        try:
            if exc_type is not None:
                await self.rollback()
        finally:
            await self._session.close()

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()