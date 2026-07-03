"""Garbage-collection operation: consults the policy, executes deletions.
"""
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Set, Tuple

from rag_backend.core.models.cache_record import CacheRecordResponse
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.gc.policy import (
    GCDecision,
    GCPolicy,
    decide_evictions,
)

logger = logging.getLogger(__name__)


@dataclass
class EvictionOutcome:
    cache_key: str
    collection_name: str
    deleted_record: bool = False
    deleted_collection: bool = False
    collection_delete_error: Optional[str] = None


@dataclass
class GCReport:
    dry_run: bool
    evicted_cache_keys: List[str] = field(default_factory=list)
    evicted_reasons: List[str] = field(default_factory=list)
    evicted_collection_names: List[str] = field(default_factory=list)
    orphan_collections: List[str] = field(default_factory=list)

    # Populated only when dry_run is False.
    deleted_record_count: int = 0
    deleted_collection_count: int = 0
    failed_collection_deletes: List[str] = field(default_factory=list)

    @property
    def total_to_delete(self) -> int:
        return len(self.evicted_collection_names) + len(self.orphan_collections)


async def evict_cache_record(
    cache_key: str,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
) -> EvictionOutcome:
    # Resolve the collection_name from the record. We need this for the
    # Qdrant deletion regardless of how the record row's deletion goes.
    async with await uow_factory() as uow:
        record = await uow.cache_records.get_by_cache_key(cache_key)

    if record is None:
        logger.warning(
            f"evict_cache_record: no record found for cache_key={cache_key[:12]}; "
            f"nothing to evict."
        )
        return EvictionOutcome(cache_key=cache_key, collection_name="")

    collection_name = record.collection_name
    outcome = EvictionOutcome(cache_key=cache_key, collection_name=collection_name)

    # Record first.
    async with await uow_factory() as uow:
        deleted_count = await uow.cache_records.delete_by_cache_keys([cache_key])
        await uow.commit()
        outcome.deleted_record = deleted_count > 0

    # Collection second.
    try:
        if await vector_store.collection_exists(collection_name):
            await vector_store.delete_collection(collection_name)
            outcome.deleted_collection = True
        else:
            logger.info(
                f"evict_cache_record: collection {collection_name} already absent; "
                f"record deletion stands."
            )
    except Exception as e:
        logger.error(
            f"evict_cache_record: failed to delete Qdrant collection "
            f"'{collection_name}': {e}"
        )
        outcome.collection_delete_error = str(e)

    return outcome


async def run_gc(
    policy: GCPolicy,
    dry_run: bool = True,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    collection_prefix: str,
) -> GCReport:
    # ---- 1. Gather state ----
    async with await uow_factory() as uow:
        records = await uow.cache_records.list_all()

    existing_collections = await vector_store.list_collections()

    # Sync inputs are only gathered when policy.require_synced is set.
    # Scrolling every collection is expensive; skip it unless needed.
    pg_unit_ids: Optional[Set[str]] = None
    content_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None
    question_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None
    if policy.require_synced:
        pg_unit_ids, content_unit_ids_per_collection, question_unit_ids_per_collection = \
            await _gather_sync_inputs(records, uow, vector_store)

    # ---- 2. Evaluate policy ----
    decision = decide_evictions(
        records=records,
        existing_collections=existing_collections,
        collection_prefix=collection_prefix,
        policy=policy,
        pg_unit_ids=pg_unit_ids,
        content_unit_ids_per_collection=content_unit_ids_per_collection,
        question_unit_ids_per_collection=question_unit_ids_per_collection,
    )

    report = _build_initial_report(decision, dry_run, records)

    if dry_run:
        logger.info(
            f"GC dry-run: would delete {len(decision.evict_cache_keys)} records "
            f"and {report.total_to_delete} Qdrant collections "
            f"({len(decision.orphan_collections)} orphans included)."
        )
        return report

    for cache_key in decision.evict_cache_keys:
        outcome = await evict_cache_record(
            cache_key,
            uow_factory=uow_factory,
            vector_store=vector_store
        )
        if outcome.deleted_record:
            report.deleted_record_count += 1
        if outcome.deleted_collection:
            report.deleted_collection_count += 1
        if outcome.collection_delete_error is not None:
            report.failed_collection_deletes.append(outcome.collection_name)

    # ---- 4. Orphan collections (no record to evict, just the collection) ----
    for collection_name in decision.orphan_collections:
        try:
            await vector_store.delete_collection(collection_name)
            report.deleted_collection_count += 1
        except Exception as e:
            logger.error(
                f"Failed to delete orphan Qdrant collection '{collection_name}': {e}"
            )
            report.failed_collection_deletes.append(collection_name)

    logger.info(
        f"GC complete: deleted {report.deleted_record_count} records, "
        f"{report.deleted_collection_count} collections. "
        f"{len(report.failed_collection_deletes)} collection deletions failed."
    )
    return report


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------


async def _gather_sync_inputs(
    records: List[CacheRecordResponse],
    uow: UnitOfWorkPort,
    vector_store: VectorStorePort,
) -> Tuple[Set[str], Dict[str, Set[str]], Dict[str, Set[str]]]:
    pg_unit_ids = await uow.law_units.get_all_ids()

    content_unit_ids_per_collection: Dict[str, Set[str]] = {}
    question_unit_ids_per_collection: Dict[str, Set[str]] = {}

    for m in records:
        content_ids, question_ids = await vector_store.get_unit_ids_by_vector_type(
            m.collection_name
        )
        content_unit_ids_per_collection[m.collection_name] = content_ids
        question_unit_ids_per_collection[m.collection_name] = question_ids

    return pg_unit_ids, content_unit_ids_per_collection, question_unit_ids_per_collection


def _build_initial_report(
    decision: GCDecision,
    dry_run: bool,
    records: List[CacheRecordResponse],
) -> GCReport:
    by_key = {m.cache_key: m for m in records}
    evicted_collection_names = [
        by_key[k].collection_name for k in decision.evict_cache_keys
    ]

    return GCReport(
        dry_run=dry_run,
        evicted_cache_keys=decision.evict_cache_keys,
        evicted_reasons=decision.reasons,
        evicted_collection_names=evicted_collection_names,
        orphan_collections=decision.orphan_collections,
    )