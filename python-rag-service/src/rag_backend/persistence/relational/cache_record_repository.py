"""Repository for IngestCacheRecord persistence and cache-key lookup."""
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import func

from rag_backend.core.models.cache_record import (
    ArmExclusion,
    CacheRecordResponse,
    RunStatus,
)
from rag_backend.persistence.relational.models import (
    IngestCacheRecord,
    IngestCacheRecordArmExclusion,
)


class CacheRecordRepository:

    def __init__(self, db: AsyncSession):
        self.db = db

    # ----------------------------------------------------------------
    # Domain emission
    # ----------------------------------------------------------------

    @staticmethod
    def _to_response(
        row: IngestCacheRecord,
        exclusions: List[IngestCacheRecordArmExclusion],
    ) -> CacheRecordResponse:
        grouped: Dict[str, List[ArmExclusion]] = defaultdict(list)
        for excl in exclusions:
            grouped[excl.arm].append(
                ArmExclusion(unit_id=excl.unit_id, reason=excl.reason)
            )
        payload: Dict[str, Any] = {
            "cache_key": row.cache_key,
            "collection_name": row.collection_name,
            "corpus_version": row.corpus_version,
            "config_snapshot": row.config_snapshot,
            "profile_names": row.profile_names,
            "status": row.status,
            "content_embedded_at": row.content_embedded_at,
            "questions_generated_at": row.questions_generated_at,
            "questions_embedded_at": row.questions_embedded_at,
            "unit_count": row.unit_count,
            "failed_repair_count": row.failed_repair_count,
            "created_at": row.created_at,
            "last_used_at": row.last_used_at,
            "arm_exclusions": dict(grouped),
        }
        return CacheRecordResponse.model_validate(payload)

    # ----------------------------------------------------------------
    # Read
    # ----------------------------------------------------------------

    async def get_by_cache_key(self, cache_key: str) -> Optional[CacheRecordResponse]:
        """Fetch a record by its cache_key. Returns None if absent."""
        stmt = select(IngestCacheRecord).where(IngestCacheRecord.cache_key == cache_key)
        result = await self.db.execute(stmt)
        row = result.scalar_one_or_none()
        return self._to_response(row, row.arm_exclusions) if row else None

    # ----------------------------------------------------------------
    # Write
    # ----------------------------------------------------------------

    async def start_run(
            self,
            cache_key: str,
            collection_name: str,
            corpus_version: str,
            config_snapshot: Dict[str, Any],
            profile_names: List[str],
    ) -> CacheRecordResponse:
        stmt = select(IngestCacheRecord).where(
            IngestCacheRecord.cache_key == cache_key
        )
        result = await self.db.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing is not None:
            existing.status = RunStatus.IN_PROGRESS
            await self.db.flush()
            # SELECT path: selectin loaded arm_exclusions on the initial
            # execute() above, so the relationship is populated.
            return self._to_response(existing, existing.arm_exclusions)

        record = IngestCacheRecord(
            cache_key=cache_key,
            collection_name=collection_name,
            corpus_version=corpus_version,
            config_snapshot=config_snapshot,
            profile_names=profile_names,
            status=RunStatus.IN_PROGRESS,
        )
        self.db.add(record)
        await self.db.flush()
        return self._to_response(record, [])

    async def mark_arm_completed(
        self,
        cache_key: str,
        arm: str,
    ) -> None:
        column_for_arm = {
            "content_embedded": IngestCacheRecord.content_embedded_at,
            "questions_generated": IngestCacheRecord.questions_generated_at,
            "questions_embedded": IngestCacheRecord.questions_embedded_at,
        }
        if arm not in column_for_arm:
            raise ValueError(
                f"Unknown arm '{arm}'. Expected one of: {sorted(column_for_arm)}."
            )

        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values({column_for_arm[arm]: func.now()})
        )
        await self.db.execute(stmt)

    async def complete_run(
        self,
        cache_key: str,
        unit_count: Optional[int] = None,
    ) -> None:
        values: Dict[str, Any] = {"status": RunStatus.COMPLETED}
        if unit_count is not None:
            values["unit_count"] = unit_count

        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values(values)
        )
        await self.db.execute(stmt)

    async def fail_run(self, cache_key: str) -> None:
        """Mark a run as failed. Treated as cache miss by future prechecks."""
        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values(status=RunStatus.FAILED)
        )
        await self.db.execute(stmt)

    async def touch_last_used(self, cache_key: str) -> None:
        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values(last_used_at=func.now())
        )
        await self.db.execute(stmt)

    async def increment_failed_repair_count(self, cache_key: str) -> None:
        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values(failed_repair_count=IngestCacheRecord.failed_repair_count + 1)
        )
        await self.db.execute(stmt)

    async def reset_failed_repair_count(self, cache_key: str) -> None:
        stmt = (
            update(IngestCacheRecord)
            .where(IngestCacheRecord.cache_key == cache_key)
            .values(failed_repair_count=0)
        )
        await self.db.execute(stmt)

    # ----------------------------------------------------------------
    # GC support
    # ----------------------------------------------------------------

    async def list_all(self) -> List[CacheRecordResponse]:
        stmt = select(IngestCacheRecord)
        result = await self.db.execute(stmt)
        return [self._to_response(r, r.arm_exclusions) for r in result.scalars().all()]

    async def delete_by_cache_keys(self, cache_keys: List[str]) -> int:
        if not cache_keys:
            return 0
        stmt = delete(IngestCacheRecord).where(IngestCacheRecord.cache_key.in_(cache_keys))
        result = await self.db.execute(stmt)
        return result.rowcount or 0

    async def delete_all(self) -> int:
        stmt = delete(IngestCacheRecord)
        result = await self.db.execute(stmt)
        return result.rowcount or 0
    # ----------------------------------------------------------------
    # Arm exclusions
    # ----------------------------------------------------------------

    async def record_arm_exclusions(
        self,
        exclusions: List[Tuple[str, str, str, str]],
    ) -> None:
        if not exclusions:
            return
        rows = [
            {
                "cache_key": cache_key,
                "arm": arm,
                "unit_id": unit_id,
                "reason": reason,
            }
            for (cache_key, arm, unit_id, reason) in exclusions
        ]
        stmt = pg_insert(IngestCacheRecordArmExclusion).values(rows)
        stmt = stmt.on_conflict_do_nothing(
            index_elements=["cache_key", "arm", "unit_id"]
        )
        await self.db.execute(stmt)