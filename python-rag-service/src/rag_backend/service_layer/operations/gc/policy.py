"""Garbage-collection policy for ingest cache records and Qdrant collections.

Three eviction signals on records:
  - Age: a record whose last_used_at is older than max_age_days.
  - Count: only the `keep_n` most recently used records survive.
  - Sync: a record whose Qdrant collection has drifted from the
    record's per-arm claims (an arm marked complete is missing points).
Orphaned Qdrant collections (collections matching the prefix but with
no corresponding record in Postgres) are always evicted.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set

from rag_backend.core.models.cache_record import CacheRecordResponse, RunStatus


@dataclass(frozen=True)
class GCPolicy:
    max_age_days: Optional[int] = None
    keep_n: Optional[int] = None
    require_synced: bool = False


@dataclass
class GCDecision:
    evict_cache_keys: List[str] = field(default_factory=list)
    orphan_collections: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    @property
    def total_collections_to_delete(self) -> int:
        return len(self.evict_cache_keys) + len(self.orphan_collections)


def decide_age_evictions(
    records: List[CacheRecordResponse],
    max_age_days: Optional[int],
    now: Optional[datetime] = None,
) -> Set[str]:
    if max_age_days is None:
        return set()

    now = now or datetime.now(timezone.utc)
    threshold = now - timedelta(days=max_age_days)
    return {
        m.cache_key for m in records
        if _last_used_at(m) < threshold
    }


def decide_count_evictions(
    records: List[CacheRecordResponse],
    keep_n: Optional[int],
) -> Set[str]:
    if keep_n is None:
        return set()

    sorted_by_recency = sorted(records, key=_last_used_at, reverse=True)
    survivors = {m.cache_key for m in sorted_by_recency[:keep_n]}
    return {m.cache_key for m in records if m.cache_key not in survivors}


def decide_sync_evictions(
    records: List[CacheRecordResponse],
    require_synced: bool,
    pg_unit_ids: Optional[Set[str]] = None,
    content_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None,
    question_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None,
) -> Set[str]:
    if not require_synced:
        return set()

    if pg_unit_ids is None or content_unit_ids_per_collection is None \
            or question_unit_ids_per_collection is None:
        raise ValueError(
            "decide_sync_evictions: require_synced=True but sync inputs "
            "were not supplied. The orchestrator must gather pg_unit_ids "
            "and the per-collection unit_id sets before evaluating policy."
        )

    out_of_sync: Set[str] = set()
    for m in records:
        content_ids = content_unit_ids_per_collection.get(m.collection_name, set())
        question_ids = question_unit_ids_per_collection.get(m.collection_name, set())
        if not is_synced(m, pg_unit_ids, content_ids, question_ids):
            out_of_sync.add(m.cache_key)
    return out_of_sync


def detect_orphan_collections(
    records: List[CacheRecordResponse],
    existing_collections: List[str],
    collection_prefix: str,
) -> List[str]:
    prefix_marker = f"{collection_prefix}__"
    app_collections = [c for c in existing_collections if c.startswith(prefix_marker)]
    recorded_names = {m.collection_name for m in records}
    return [c for c in app_collections if c not in recorded_names]


def is_synced(
    record: CacheRecordResponse,
    pg_unit_ids: Set[str],
    content_unit_ids: Set[str],
    question_unit_ids: Set[str],
) -> bool:
    if record.content_embedded_at is not None:
        excluded = {e.unit_id for e in record.arm_exclusions.get("content_embedded", [])}
        expected = pg_unit_ids - excluded
        if not expected.issubset(content_unit_ids):
            return False
    if record.questions_embedded_at is not None:
        excluded = {e.unit_id for e in record.arm_exclusions.get("questions_embedded", [])}
        expected = pg_unit_ids - excluded
        if not expected.issubset(question_unit_ids):
            return False
    return True


# ----------------------------------------------------------------
# Aggregator. Composes the per-signal functions into a single decision.
# ----------------------------------------------------------------


def decide_evictions(
    records: List[CacheRecordResponse],
    existing_collections: List[str],
    collection_prefix: str,
    policy: GCPolicy,
    now: Optional[datetime] = None,
    pg_unit_ids: Optional[Set[str]] = None,
    content_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None,
    question_unit_ids_per_collection: Optional[Dict[str, Set[str]]] = None,
) -> GCDecision:
    aged_out = decide_age_evictions(records, policy.max_age_days, now=now)
    over_count = decide_count_evictions(records, policy.keep_n)
    out_of_sync = decide_sync_evictions(
        records,
        require_synced=policy.require_synced,
        pg_unit_ids=pg_unit_ids,
        content_unit_ids_per_collection=content_unit_ids_per_collection,
        question_unit_ids_per_collection=question_unit_ids_per_collection,
    )

    to_evict = aged_out | over_count | out_of_sync

    decision = GCDecision()
    for m in records:
        if m.cache_key not in to_evict:
            continue
        decision.evict_cache_keys.append(m.cache_key)
        decision.reasons.append(
            _reason_for(m, aged_out, over_count, out_of_sync, policy)
        )

    decision.orphan_collections = detect_orphan_collections(
        records, existing_collections, collection_prefix,
    )

    return decision


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------


def _last_used_at(record: CacheRecordResponse) -> datetime:
    if record.last_used_at is not None:
        return record.last_used_at

    # Treat untouched records as infinitely old so they naturally
    # sink to the bottom of the keep_n sort and trigger age evictions.
    return datetime.min.replace(tzinfo=timezone.utc)


def _reason_for(
    record: CacheRecordResponse,
    aged_out: Set[str],
    over_count: Set[str],
    out_of_sync: Set[str],
    policy: GCPolicy,
) -> str:
    reasons: List[str] = []
    if record.cache_key in aged_out:
        reasons.append(f"older than {policy.max_age_days}d")
    if record.cache_key in over_count:
        reasons.append(f"beyond keep_n={policy.keep_n}")
    if record.cache_key in out_of_sync:
        reasons.append("out of sync")
    if record.status == RunStatus.FAILED:
        reasons.append("status=failed")
    elif record.status == RunStatus.IN_PROGRESS:
        reasons.append("status=in_progress (likely abandoned)")
    return ", ".join(reasons) if reasons else "policy match"