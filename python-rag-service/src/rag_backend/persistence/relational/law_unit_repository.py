import base64
from typing import Dict, List, Optional, Sequence, Set

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_backend.persistence.relational.models import HypotheticalQuestion, LawUnit
from rag_backend.core.models.law_unit import LawUnitCreate, LawUnitResponse
from rag_backend.core.models.pagination import Page
from rag_backend.core.rag.ingestion.enrichment_dto import GeneratedQuestion, GeneratedQuestions


class LawUnitRepository:

    def __init__(self, db: AsyncSession):
        self.db = db

    # ----------------------------------------------------------------
    # Domain emission
    # ----------------------------------------------------------------

    @staticmethod
    def _to_response(row: LawUnit) -> LawUnitResponse:
        return LawUnitResponse(
            id=row.id,
            content=row.content,
            unit_type=row.unit_type,
            meta_info=row.meta_info,
            parent_id=row.parent_id,
        )

    # ----------------------------------------------------------------
    # Cursor codec (opaque base64 over the last-seen id)
    # ----------------------------------------------------------------

    @staticmethod
    def _encode_cursor(last_id: str) -> str:
        return base64.urlsafe_b64encode(last_id.encode("utf-8")).decode("ascii")

    @staticmethod
    def _decode_cursor(cursor: str) -> str:
        try:
            return base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        except Exception as exc:  # binascii.Error or UnicodeDecodeError
            raise ValueError(f"Malformed pagination cursor: {cursor!r}.") from exc

    # ----------------------------------------------------------------
    # LawUnit read/write
    # ----------------------------------------------------------------

    async def create(self, unit_in: LawUnitCreate) -> LawUnitResponse:
        """Create a single LawUnit record from a Pydantic schema."""
        values = unit_in.model_dump(by_alias=False)
        db_obj = LawUnit(**values)

        self.db.add(db_obj)
        # flush() instead of commit() to respect the Unit of Work pattern.
        await self.db.flush()
        await self.db.refresh(db_obj)
        return self._to_response(db_obj)

    async def get(self, unit_id: str) -> Optional[LawUnitResponse]:
        stmt = select(LawUnit).where(LawUnit.id == unit_id)
        result = await self.db.execute(stmt)
        row = result.scalar_one_or_none()
        return self._to_response(row) if row else None

    async def get_all_ids(self) -> Set[str]:
        stmt = select(LawUnit.id)
        result = await self.db.execute(stmt)
        return {row[0] for row in result.all()}

    async def count_all(self) -> int:
        stmt = select(func.count()).select_from(LawUnit)
        result = await self.db.scalar(stmt)
        return int(result or 0)

    async def get_by_ids(self, unit_ids: List[str]) -> Sequence[LawUnitResponse]:
        if not unit_ids:
            return []
        stmt = select(LawUnit).where(LawUnit.id.in_(unit_ids))
        result = await self.db.execute(stmt)
        rows = result.scalars().all()
        return [self._to_response(r) for r in rows]

    async def get_children(self, parent_id: str) -> Sequence[LawUnitResponse]:
        stmt = select(LawUnit).where(LawUnit.parent_id == parent_id)
        result = await self.db.execute(stmt)
        rows = result.scalars().all()
        return [self._to_response(r) for r in rows]

    async def bulk_upsert(self, units_in: List[LawUnitCreate]) -> int:
        if not units_in:
            return 0

        postgres_fields = set(LawUnitCreate.model_fields.keys())
        values = [
            obj.model_dump(by_alias=False, include=postgres_fields)
            for obj in units_in
        ]

        stmt = insert(LawUnit).values(values)
        update_dict = {
            col.name: col
            for col in stmt.excluded  # type: ignore[attr-defined]
            if col.name != "id"
        }
        stmt = stmt.on_conflict_do_update(
            index_elements=[LawUnit.id],
            set_=update_dict,
        )

        await self.db.execute(stmt)
        return len(values)

    async def list_window(
        self, cursor: Optional[str], limit: int
    ) -> Page[LawUnitResponse]:
        if limit < 1:
            raise ValueError(f"list_window: limit must be >= 1, got {limit}.")

        stmt = select(LawUnit)
        if cursor is not None:
            last_id = self._decode_cursor(cursor)
            stmt = stmt.where(LawUnit.id > last_id)
        stmt = stmt.order_by(LawUnit.id.asc()).limit(limit + 1)

        result = await self.db.execute(stmt)
        rows = result.scalars().all()

        has_more = len(rows) > limit
        page_rows = rows[:limit] if has_more else rows
        items = [self._to_response(r) for r in page_rows]
        next_cursor = (
            self._encode_cursor(page_rows[-1].id) if has_more and page_rows else None
        )
        total = await self.count_all() if cursor is None else None

        return Page[LawUnitResponse](
            items=items,
            next_cursor=next_cursor,
            total=total,
        )

    # ----------------------------------------------------------------
    # HypotheticalQuestion read/write
    # ----------------------------------------------------------------

    async def write_hypothetical_questions(
        self,
        generated: List[GeneratedQuestions],
    ) -> None:
        if not generated:
            return

        unit_ids = [g.unit.id for g in generated]
        delete_stmt = delete(HypotheticalQuestion).where(
            HypotheticalQuestion.law_unit_id.in_(unit_ids)
        )
        await self.db.execute(delete_stmt)

        rows = [
            {
                "law_unit_id": g.unit.id,
                "question_text": q.text,
                "text_hash": q.text_hash,
                "generation_model": g.generation_model,
            }
            for g in generated
            for q in g.questions
        ]
        if not rows:
            return

        # on_conflict_do_nothing guards the (law_unit_id, text_hash)
        # unique constraint -- if the LLM produces a question that
        # hashes to the same value as another (within the same unit),
        # we keep one row.
        stmt = insert(HypotheticalQuestion).values(rows)
        stmt = stmt.on_conflict_do_nothing(
            index_elements=["law_unit_id", "text_hash"],
        )
        await self.db.execute(stmt)

    async def read_hypothetical_questions(
        self,
        units: List[LawUnitCreate],
    ) -> List[GeneratedQuestions]:
        if not units:
            return []

        unit_ids = [u.id for u in units]
        stmt = (
            select(
                HypotheticalQuestion.law_unit_id,
                HypotheticalQuestion.question_text,
                HypotheticalQuestion.text_hash,
                HypotheticalQuestion.generation_model,
            )
            .where(HypotheticalQuestion.law_unit_id.in_(unit_ids))
            .order_by(HypotheticalQuestion.law_unit_id, HypotheticalQuestion.id)
        )
        rows = await self.db.execute(stmt)

        by_unit: Dict[str, List[GeneratedQuestion]] = {uid: [] for uid in unit_ids}
        model_by_unit: Dict[str, Optional[str]] = {uid: None for uid in unit_ids}
        for law_unit_id, question_text, text_hash, generation_model in rows.all():
            by_unit[law_unit_id].append(
                GeneratedQuestion(text=question_text, text_hash=text_hash)
            )
            model_by_unit[law_unit_id] = generation_model

        return [
            GeneratedQuestions(
                unit=u,
                questions=by_unit[u.id],
                generation_model=model_by_unit[u.id] or "unknown",
            )
            for u in units
        ]