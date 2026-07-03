"""Ports for the relational persistence subsystem (Postgres).
"""
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple

from rag_backend.core.models.cache_record import CacheRecordResponse
from rag_backend.core.models.labels import LabelResponse
from rag_backend.core.models.law_unit import LawUnitCreate, LawUnitResponse
from rag_backend.core.models.pagination import Page
from rag_backend.core.rag.ingestion.enrichment_dto import GeneratedQuestions


class LawUnitPort(Protocol):
    """The relational LawUnit repository's published surface."""

    async def create(self, unit_in: LawUnitCreate) -> LawUnitResponse: ...
    async def get(self, unit_id: str) -> Optional[LawUnitResponse]: ...
    async def get_all_ids(self) -> Set[str]: ...
    async def count_all(self) -> int: ...
    async def get_by_ids(self, unit_ids: List[str]) -> Sequence[LawUnitResponse]: ...
    async def get_children(self, parent_id: str) -> Sequence[LawUnitResponse]: ...
    async def bulk_upsert(self, units_in: List[LawUnitCreate]) -> int: ...
    async def write_hypothetical_questions(
        self, generated: List[GeneratedQuestions]
    ) -> None: ...
    async def read_hypothetical_questions(
        self, units: List[LawUnitCreate]
    ) -> List[GeneratedQuestions]: ...

    async def list_window(
        self, cursor: Optional[str], limit: int
    ) -> Page[LawUnitResponse]:
        ...


class CacheRecordPort(Protocol):
    """The IngestCacheRecord repository's published surface."""

    async def get_by_cache_key(self, cache_key: str) -> Optional[CacheRecordResponse]: ...
    async def start_run(
        self,
        cache_key: str,
        collection_name: str,
        corpus_version: str,
        config_snapshot: Dict[str, Any],
        profile_names: List[str],
    ) -> CacheRecordResponse: ...
    async def mark_arm_completed(self, cache_key: str, arm: str) -> None: ...
    async def complete_run(
        self, cache_key: str, unit_count: Optional[int] = None
    ) -> None: ...
    async def fail_run(self, cache_key: str) -> None: ...
    async def touch_last_used(self, cache_key: str) -> None: ...
    async def increment_failed_repair_count(self, cache_key: str) -> None: ...
    async def reset_failed_repair_count(self, cache_key: str) -> None: ...
    async def list_all(self) -> List[CacheRecordResponse]: ...
    async def delete_by_cache_keys(self, cache_keys: List[str]) -> int: ...
    async def delete_all(self) -> int: ...

    async def record_arm_exclusions(
        self,
        exclusions: List[Tuple[str, str, str, str]],
    ) -> None:
        """Persist a batch of (cache_key, arm, unit_id, reason) tuples."""
        ...


class UnitOfWorkPort(Protocol):
    """The relational Unit of Work -- one transaction, three repositories."""

    law_units: LawUnitPort
    cache_records: CacheRecordPort
    labels: "LabelsRepositoryPort"

    async def __aenter__(self) -> "UnitOfWorkPort": ...
    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None: ...
    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...


class LabelsRepositoryPort(Protocol):

    async def record_label(
        self,
        normalized_query: str,
        target_unit_id: str,
        raw_query: str,
        workflow_id: str,
        recipe_name: str,
        relevance: int = 1,
    ) -> None:
        """Persist a labelled (query, target) pair if absent."""
        ...

    async def list_labels_for_query(
        self, normalized_query: str
    ) -> Sequence[LabelResponse]: ...

    async def list_all(self) -> Sequence[LabelResponse]: ...


class RelationalSchemaPort(Protocol):
    """
    Schema-level (DDL) control of the relational store.
    """

    async def reset_schema(self) -> None: ...