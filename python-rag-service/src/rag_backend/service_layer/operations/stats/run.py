"""Stats procedure: gather diagnostic data across Postgres, Qdrant,
and Neo4j.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Awaitable, Callable, List, Optional, Set


from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.gc.policy import is_synced

logger = logging.getLogger(__name__)


@dataclass
class CacheRecordSummary:
    cache_key: str
    collection_name: str
    status: str
    points_count: Optional[int]
    profile_names: List[str]
    content_embedded_at: Optional[datetime]
    questions_generated_at: Optional[datetime]
    questions_embedded_at: Optional[datetime]
    failed_repair_count: int
    last_used_at: datetime
    sync_status: Optional[str] = None


@dataclass
class StatsReport:
    # Postgres
    pg_unit_count: int = 0
    postgres_error: Optional[str] = None

    # Cache + Qdrant
    cache_record_summaries: List[CacheRecordSummary] = field(default_factory=list)
    completed_record_count: int = 0
    qdrant_collection_count: int = 0
    qdrant_total_points: int = 0
    orphan_collection_names: List[str] = field(default_factory=list)
    qdrant_error: Optional[str] = None

    # Neo4j
    neo4j_node_count: int = 0
    neo4j_error: Optional[str] = None


async def gather_stats(
    check_sync: bool = False,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    graph_repository: GraphPort,
    collection_prefix: str,
) -> StatsReport:
    report = StatsReport()

    # 1. Postgres LawUnit count
    try:
        async with await uow_factory() as uow:
            report.pg_unit_count = await uow.law_units.count_all()
    except Exception as e:
        report.postgres_error = str(e)
        logger.warning(f"gather_stats: Postgres unreachable: {e}")

    # 2. Cache records + per-collection Qdrant counts
    try:
        async with await uow_factory() as uow:
            records = await uow.cache_records.list_all()

        prefix_marker = f"{collection_prefix}__"
        all_qdrant = await vector_store.list_collections()
        app_collections = [c for c in all_qdrant if c.startswith(prefix_marker)]
        report.qdrant_collection_count = len(app_collections)

        # Aggregate point count across all rag_backend collections
        per_collection_counts = {}
        for name in app_collections:
            points = await vector_store.get_points_count(name)
            per_collection_counts[name] = points
            if points is not None:
                report.qdrant_total_points += points

        report.completed_record_count = sum(
            1 for m in records if m.status.value == "completed"
        )

        # Optional sync inputs (expensive)
        pg_unit_ids: Set[str] = set()
        content_per_collection = {}
        question_per_collection = {}
        if check_sync and records:
            try:
                async with await uow_factory() as uow:
                    pg_unit_ids = await uow.law_units.get_all_ids()
                for m in records:
                    content_ids, question_ids = await vector_store.get_unit_ids_by_vector_type(
                        m.collection_name
                    )
                    content_per_collection[m.collection_name] = content_ids
                    question_per_collection[m.collection_name] = question_ids
            except Exception as e:
                # Sync-gathering failed mid-way: surface but keep going
                # so the operator still gets the non-sync rows.
                logger.warning(f"gather_stats: sync gather failed: {e}")

        # Build per-record summaries
        for m in sorted(records, key=lambda m: m.last_used_at, reverse=True):
            sync_status: Optional[str] = None
            if check_sync:
                synced = is_synced(
                    m,
                    pg_unit_ids,
                    content_per_collection.get(m.collection_name, set()),
                    question_per_collection.get(m.collection_name, set()),
                )
                sync_status = "synced" if synced else "out_of_sync"

            report.cache_record_summaries.append(
                CacheRecordSummary(
                    cache_key=m.cache_key,
                    collection_name=m.collection_name,
                    status=m.status.value,
                    points_count=per_collection_counts.get(m.collection_name),
                    profile_names=list(m.profile_names) if m.profile_names else [],
                    content_embedded_at=m.content_embedded_at,
                    questions_generated_at=m.questions_generated_at,
                    questions_embedded_at=m.questions_embedded_at,
                    failed_repair_count=m.failed_repair_count,
                    last_used_at=m.last_used_at,
                    sync_status=sync_status,
                )
            )

        # Orphan collections (Qdrant remembers, Postgres doesn't)
        recorded_names = {m.collection_name for m in records}
        report.orphan_collection_names = [
            c for c in app_collections if c not in recorded_names
        ]
    except Exception as e:
        report.qdrant_error = str(e)
        logger.warning(f"gather_stats: Qdrant/cache gather failed: {e}")

    # 3. Neo4j node count
    try:
        report.neo4j_node_count = await graph_repository.count_nodes()
    except Exception as e:
        report.neo4j_error = str(e)
        logger.warning(f"gather_stats: Neo4j unreachable: {e}")

    return report