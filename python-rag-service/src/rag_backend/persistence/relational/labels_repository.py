"""Repository for query-target relevance labels."""
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_backend.core.models.labels import LabelResponse
from rag_backend.persistence.relational.models import QueryTargetLabel


class LabelsRepository:

    def __init__(self, db: AsyncSession):
        self.db = db

    @staticmethod
    def _to_response(row: QueryTargetLabel) -> LabelResponse:
        return LabelResponse(
            normalized_query=row.normalized_query,
            target_unit_id=row.target_unit_id,
            raw_query=row.raw_query,
            workflow_id=row.workflow_id,
            recipe_name=row.recipe_name,
            relevance=row.relevance,
            created_at=row.created_at,
        )

    async def record_label(
        self,
        normalized_query: str,
        target_unit_id: str,
        raw_query: str,
        workflow_id: str,
        recipe_name: str,
        relevance: int = 1,
    ) -> None:
        stmt = pg_insert(QueryTargetLabel).values(
            normalized_query=normalized_query,
            target_unit_id=target_unit_id,
            raw_query=raw_query,
            workflow_id=workflow_id,
            recipe_name=recipe_name,
            relevance=relevance,
        ).on_conflict_do_nothing(
            index_elements=["normalized_query", "target_unit_id"],
        )
        await self.db.execute(stmt)

    async def list_labels_for_query(
        self, normalized_query: str
    ) -> Sequence[LabelResponse]:
        """Return every labelled target for one normalized query."""
        stmt = select(QueryTargetLabel).where(
            QueryTargetLabel.normalized_query == normalized_query
        )
        result = await self.db.execute(stmt)
        return [self._to_response(row) for row in result.scalars().all()]

    async def list_all(self) -> Sequence[LabelResponse]:
        """Return every label row. Diagnostic / export surface."""
        stmt = select(QueryTargetLabel)
        result = await self.db.execute(stmt)
        return [self._to_response(row) for row in result.scalars().all()]