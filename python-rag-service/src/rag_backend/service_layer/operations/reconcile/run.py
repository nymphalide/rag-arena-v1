"""Reconcile procedure: detect and remediate drift between Postgres,
Qdrant, and Neo4j for one cache record.
"""
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List, Optional, Set, Tuple

from pydantic import TypeAdapter

from rag_backend.core.models.cache_record import CacheRecordResponse
from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.task_configs import QuOTEConfig
from rag_backend.core.models.run_config import GraphConfig, SharedConfig, VectorConfig
from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.service_layer.operations.gc.policy import is_synced
from rag_backend.service_layer.operations.gc.run import EvictionOutcome, evict_cache_record
from rag_backend.service_layer.orchestrators.ingestion.invoke import (
    submit_graph_ingest,
    submit_vector_upsert_by_name,
)

logger = logging.getLogger(__name__)


@dataclass
class ReconcileReport:

    cache_key: str = ""
    collection_name: str = ""
    record_status: str = ""
    failed_repair_count: int = 0
    content_embedded_at: Optional[object] = None
    questions_generated_at: Optional[object] = None
    questions_embedded_at: Optional[object] = None

    pg_unit_count: int = 0
    qdrant_collection_absent: bool = False
    synced: bool = False
    missing_content_in_qdrant: List[str] = field(default_factory=list)
    missing_questions_in_qdrant: List[str] = field(default_factory=list)
    missing_in_neo4j: List[str] = field(default_factory=list)

    # Mutation outcome
    repair_attempted: bool = False
    vector_repair_succeeded: bool = False
    graph_repair_succeeded: bool = False
    eviction_attempted: bool = False
    eviction: Optional[EvictionOutcome] = None
    repair_unavailable_reason: Optional[str] = None

    # Resolution sentinel: no record matched the request.
    not_found: bool = False


# Sentinel return for "no records at all" -- procedure returns a
# ReconcileReport with not_found=True and an empty cache_key.
_NO_RECORDS_REPORT = ReconcileReport(not_found=True)


async def run_reconcile(
    cache_key: Optional[str],
    auto_fix: bool,
    evict_instead: bool,
    *,
    uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    vector_store: VectorStorePort,
    graph_repository: GraphPort,
) -> ReconcileReport:
    # 1. Resolve which record to reconcile against, and read the
    #    Postgres source of truth, within one UoW scope.
    async with await uow_factory() as uow:
        if cache_key is not None:
            record = await uow.cache_records.get_by_cache_key(cache_key)
            if record is None:
                return ReconcileReport(cache_key=cache_key, not_found=True)
        else:
            records = await uow.cache_records.list_all()
            if not records:
                return _NO_RECORDS_REPORT
            record = max(records, key=lambda m: m.last_used_at)

        # 2. Postgres source of truth (same UoW scope for cheapness)
        pg_ids = await uow.law_units.get_all_ids()

    report = _initial_report_from_record(record, len(pg_ids))

    # 3. Per-arm Qdrant unit_ids for this collection
    content_ids, question_ids = await vector_store.get_unit_ids_by_vector_type(
        record.collection_name
    )
    report.qdrant_collection_absent = not await vector_store.collection_exists(
        record.collection_name
    )

    # 4. Neo4j IDs (global; graph is single-tenant)
    neo4j_ids: Set[str] = await graph_repository.get_all_lawunit_ids()

    # 5. Per-arm drift detection
    report.synced = is_synced(record, pg_ids, content_ids, question_ids)

    content_excluded = {
        e.unit_id for e in record.arm_exclusions.get("content_embedded", [])
    }
    question_excluded = {
        e.unit_id for e in record.arm_exclusions.get("questions_embedded", [])
    }
    report.missing_content_in_qdrant = (
        sorted((pg_ids - content_excluded) - content_ids)
        if record.content_embedded_at is not None
        else []
    )
    report.missing_questions_in_qdrant = (
        sorted((pg_ids - question_excluded) - question_ids)
        if record.questions_embedded_at is not None
        else []
    )
    report.missing_in_neo4j = sorted(pg_ids - neo4j_ids)

    # 6. Branch on mutation request
    if not auto_fix and not evict_instead:
        return report

    if evict_instead:
        report.eviction_attempted = True
        report.eviction = await evict_cache_record(
            record.cache_key, uow_factory=uow_factory, vector_store=vector_store
        )
        if report.missing_in_neo4j:
            _, profiles = _reconstruct_config_from_snapshot(record)
            dense_profile = _pick_dense_profile(profiles)
            if dense_profile is None:
                report.repair_unavailable_reason = (
                    "Record has no usable profile config snapshot (no "
                    "dense profile present); cannot run graph repair. "
                    "Re-ingest from scratch."
                )
            else:
                graph_config = GraphConfig(embedding_profile=dense_profile)
                shared = SharedConfig(
                    version_hash=record.corpus_version,
                    cache_key=record.cache_key,
                )
                try:
                    await submit_graph_ingest(
                        graph_config,
                        report.missing_in_neo4j,
                        shared,
                    )
                    report.graph_repair_succeeded = True
                except Exception as e:
                    logger.error(f"reconcile evict_instead: graph repair failed: {e}")
        return report

    # auto_fix path
    report.repair_attempted = True

    quote_config, profiles = _reconstruct_config_from_snapshot(record)
    if not profiles or quote_config is None:
        report.repair_unavailable_reason = (
            "Record has no QuOTE/profile config snapshot; cannot "
            "repair. Use --evict-instead and re-ingest from scratch."
        )
        return report

    missing_in_qdrant = sorted(
        set(report.missing_content_in_qdrant) | set(report.missing_questions_in_qdrant)
    )

    if missing_in_qdrant:
        repair_content_arm = bool(report.missing_content_in_qdrant)
        repair_questions_arm = bool(report.missing_questions_in_qdrant)

        try:
            vector_config = VectorConfig(
                profiles=profiles,
                profile_names=[],  # display-only metadata; repair does not consume it
                quote_config=quote_config,
                regenerate_questions=False,
                embed_content_arm=repair_content_arm,
                embed_questions_arm=repair_questions_arm,
            )
            shared = SharedConfig(
                version_hash=record.corpus_version,
                cache_key=record.cache_key,
            )
            await submit_vector_upsert_by_name(
                vector_config,
                missing_in_qdrant,
                record.collection_name,
                shared,
            )
            report.vector_repair_succeeded = True
        except Exception as e:
            logger.error(f"reconcile auto_fix: vector repair failed: {e}")

    if report.missing_in_neo4j:
        dense_profile = _pick_dense_profile(profiles)
        if dense_profile is None:
            logger.error(
                "reconcile auto_fix: snapshot has no dense profile; "
                "cannot run graph repair."
            )
        else:
            graph_config = GraphConfig(embedding_profile=dense_profile)
            shared = SharedConfig(
                version_hash=record.corpus_version,
                cache_key=record.cache_key,
            )
            try:
                await submit_graph_ingest(
                    graph_config,
                    report.missing_in_neo4j,
                    shared,
                )
                report.graph_repair_succeeded = True
            except Exception as e:
                logger.error(f"reconcile auto_fix: graph repair failed: {e}")

    return report


_PROFILE_ADAPTER: TypeAdapter = TypeAdapter(VectorStrategyConfig)


def _reconstruct_config_from_snapshot(
    record: CacheRecordResponse,
) -> Tuple[Optional[QuOTEConfig], List[VectorStrategyConfig]]:
    snapshot = record.config_snapshot or {}
    quote_dict = snapshot.get("quote")
    profiles_dump = snapshot.get("profiles")
    if quote_dict is None or not profiles_dump:
        return None, []
    quote_config = QuOTEConfig.model_validate(quote_dict)
    profiles = [_PROFILE_ADAPTER.validate_python(p) for p in profiles_dump]
    return quote_config, profiles


def _pick_dense_profile(
    profiles: List[VectorStrategyConfig],
) -> Optional[VectorStrategyConfig]:
    return next(
        (p for p in profiles if p.output_kind is VectorOutputKind.DENSE),
        None,
    )


def _initial_report_from_record(record: CacheRecordResponse, pg_unit_count: int) -> ReconcileReport:
    return ReconcileReport(
        cache_key=record.cache_key,
        collection_name=record.collection_name,
        record_status=record.status.value,
        failed_repair_count=record.failed_repair_count,
        content_embedded_at=record.content_embedded_at,
        questions_generated_at=record.questions_generated_at,
        questions_embedded_at=record.questions_embedded_at,
        pg_unit_count=pg_unit_count,
    )