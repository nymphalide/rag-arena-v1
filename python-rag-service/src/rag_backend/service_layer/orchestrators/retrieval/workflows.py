"""DBOS workflow layer for the retrieval stage.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from dbos import DBOS  # type: ignore

from rag_backend.core.models.cache_key import derive_collection_name
from rag_backend.core.models.retrieval_config import (
    CrossCardMetricsConfig,
    RetrievalConfig,
)
from rag_backend.core.rag.retrieval.exceptions import (
    CacheKeyDriftError,
    DuplicateWorkflowIdsError,
    JudgeProfileDriftError,
    QueryDriftError,
    RerankerSettingDriftError,
)
from rag_backend.core.rag.retrieval.types import (
    CrossCardMetrics,
    FusionProvenance,
    ProcessedQuery,
    RetrievedChunk,
    RunCard,
    ScoredCandidate,
)
from rag_backend.service_layer.orchestrators.retrieval.bundles import RetrievalBundle
from rag_backend.service_layer.orchestrators.retrieval.payloads import decode_config

logger = logging.getLogger(__name__)


# =============================================================================
# Bundle slot
# =============================================================================

_bundle: Optional[RetrievalBundle] = None

_UNBOUND_MSG = (
    "Retrieval workflow invoked before bind_bundle() ran. The worker "
    "composition root must call bind_all(WorkerBundle) before "
    "launch_dbos()."
)


def bind_bundle(bundle: RetrievalBundle) -> None:
    """Bind the retrieval bundle. Called once at worker boot (LAW-15.e)."""
    global _bundle
    if _bundle is not None:
        raise RuntimeError(
            "bind_bundle() called twice for the retrieval stage. The "
            "worker composition root must bind exactly once at boot, "
            "before launch_dbos()."
        )
    _bundle = bundle


# =============================================================================
# Retrieve-pipeline private helpers
# =============================================================================


async def _prepare_query(
    cfg: RetrievalConfig, query: str, b: RetrievalBundle,
) -> ProcessedQuery:
    normalized = (
        b.query_processing.normalize(query)
        if cfg.query_processing.normalize
        else query
    )
    expansions = (
        b.query_processing.expand_synonyms(
            normalized, cfg.query_processing.max_expansions,
        )
        if cfg.query_processing.expand_synonyms
        else []
    )
    concepts = (
        await b.query_processing.extract_concepts(normalized)
        if cfg.query_processing.extract_concepts
        else []
    )
    return ProcessedQuery(
        raw=query, normalized=normalized,
        expansions=expansions, concepts=concepts,
    )


def _prune_provenance_to(
    chunks: Sequence[RetrievedChunk],
    provenance: Optional[FusionProvenance],
) -> Optional[FusionProvenance]:
    if provenance is None:
        return None
    kept_ids = {c.unit_id for c in chunks}
    return FusionProvenance(
        arms=provenance.arms,
        per_chunk_contributions={
            uid: contribs
            for uid, contribs in provenance.per_chunk_contributions.items()
            if uid in kept_ids
        },
    )


async def _finalize_run(
    pq: ProcessedQuery,
    cfg: RetrievalConfig,
    query: str,
    b: RetrievalBundle,
    candidates: List[ScoredCandidate],
    target_unit_id: Optional[str],
    fusion_provenance: Optional[FusionProvenance] = None,
) -> RunCard:
    chunks = await b.hydration.hydrate(candidates)
    if cfg.reranker is not None:
        chunks = await b.reranker.rerank(
            query=pq.normalized,
            chunks=chunks,
            profile=cfg.reranker.reranker_profile,
        )
    ranked_pool_ids = [c.unit_id for c in chunks]
    chunks = chunks[: cfg.retriever.top_k]

    card_metrics, diagnostics = await b.metrics.per_card(
        query=pq.normalized,
        chunks=chunks,
        ranked_pool_ids=ranked_pool_ids,
        target_unit_id=target_unit_id,
        config=cfg.per_card_metrics,
    )

    if target_unit_id is not None:
        await b.labels.record_label(
            normalized_query=pq.normalized,
            raw_query=query,
            target_unit_id=target_unit_id,
            workflow_id=DBOS.workflow_id,
            recipe_name=cfg.retriever.recipe_name,
            relevance=1,
        )

    return RunCard(
        query=query,
        recipe_snapshot=cfg.retriever,
        reranker_snapshot=(
            cfg.reranker.reranker_profile if cfg.reranker is not None else None
        ),
        chunks=list(chunks),
        metrics=card_metrics,
        diagnostics=diagnostics,
        shared=cfg.shared,
        fusion_provenance=_prune_provenance_to(chunks, fusion_provenance),
    )


async def _run_retrieve_pipeline(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
    retrieve_step: Callable[
        [ProcessedQuery, RetrievalConfig, str],
        Awaitable[List[ScoredCandidate]],
    ],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    b = _bundle
    cfg = decode_config(RetrievalConfig, config_json)
    collection_name = derive_collection_name(
        cache_key=cfg.shared.cache_key,
        prefix=b.collection_name_prefix,
    )
    pq = await _prepare_query(cfg, query, b)
    candidates = await retrieve_step(pq, cfg.retriever, collection_name)
    return await _finalize_run(
        pq, cfg, query, b, candidates, target_unit_id,
        fusion_provenance=None,
    )


# =============================================================================
# Seven retrieve_* workflows -- thin per-kind wrappers
# =============================================================================


@DBOS.workflow()
async def retrieve_dense(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.dense_retrieve,
    )


@DBOS.workflow()
async def retrieve_sparse(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.sparse_retrieve,
    )


@DBOS.workflow()
async def retrieve_multivector(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.multivector_retrieve,
    )


@DBOS.workflow()
async def retrieve_native_hybrid(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.native_hybrid_retrieve,
    )


@DBOS.workflow()
async def retrieve_quote(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    cfg = decode_config(RetrievalConfig, config_json)
    await _bundle.cache_records.assert_quote_arm_ingested(cfg.shared.cache_key)
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.quote_retrieve,
    )


@DBOS.workflow()
async def retrieve_concept_anchored_graph(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    return await _run_retrieve_pipeline(
        config_json, query, target_unit_id,
        retrieve_step=_bundle.retrieval.concept_anchored_graph_retrieve,
    )


@DBOS.workflow()
async def retrieve_hybrid_rrf(
    config_json: Dict[str, Any],
    query: str,
    target_unit_id: Optional[str],
) -> RunCard:
    assert _bundle is not None, _UNBOUND_MSG
    b = _bundle
    cfg = decode_config(RetrievalConfig, config_json)
    collection_name = derive_collection_name(
        cache_key=cfg.shared.cache_key,
        prefix=b.collection_name_prefix,
    )
    pq = await _prepare_query(cfg, query, b)
    fusion_result = await b.retrieval.hybrid_rrf_retrieve(
        pq, cfg.retriever, collection_name,
    )
    return await _finalize_run(
        pq, cfg, query, b,
        candidates=list(fusion_result.candidates),
        target_unit_id=target_unit_id,
        fusion_provenance=fusion_result.provenance,
    )


# =============================================================================
# compute_cross_metrics -- comparison side
# =============================================================================


@DBOS.workflow()
async def compute_cross_metrics(
    workflow_ids: List[str],
    cross_config_json: Dict[str, Any],
) -> CrossCardMetrics:
    assert _bundle is not None, _UNBOUND_MSG
    b = _bundle
    cross_config = decode_config(CrossCardMetricsConfig, cross_config_json)

    if not workflow_ids:
        raise ValueError("workflow_ids must be non-empty")
    if len(set(workflow_ids)) != len(workflow_ids):
        raise DuplicateWorkflowIdsError(workflow_ids)

    id_card_pairs = await b.metrics.fetch_cards_by_workflow_ids(workflow_ids)
    _validate_cache_key_uniformity(id_card_pairs)
    _validate_query_uniformity(id_card_pairs)
    _validate_judge_profile_uniformity(id_card_pairs)
    _validate_reranker_setting_uniformity(id_card_pairs)

    return await b.metrics.cross_card(id_card_pairs, cross_config)


# =============================================================================
# Cross-card uniformity validators
# =============================================================================


def _validate_judge_profile_uniformity(
    id_card_pairs: List[tuple],
) -> None:
    snapshots = [card.metrics.judge_profile_snapshot for _, card in id_card_pairs]
    distinct = {
        s.model_dump_json() if s is not None else None
        for s in snapshots
    }
    if len(distinct) > 1:
        raise JudgeProfileDriftError(snapshots)


def _validate_reranker_setting_uniformity(
    id_card_pairs: List[tuple],
) -> None:
    snapshots = [card.reranker_snapshot for _, card in id_card_pairs]
    distinct = {
        s.model_dump_json() if s is not None else None
        for s in snapshots
    }
    if len(distinct) > 1:
        raise RerankerSettingDriftError(snapshots)


def _validate_query_uniformity(
    id_card_pairs: List[tuple],
) -> None:
    queries = [card.query for _, card in id_card_pairs]
    if len(set(queries)) > 1:
        raise QueryDriftError(queries)


def _validate_cache_key_uniformity(
    id_card_pairs: List[tuple],
) -> None:
    cache_keys = [card.shared.cache_key for _, card in id_card_pairs]
    if len(set(cache_keys)) > 1:
        raise CacheKeyDriftError(cache_keys)