"""DBOS step layer for the retrieval stage.
"""
from __future__ import annotations

import logging
from typing import (
    Awaitable,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from dbos import DBOS, DBOSConfiguredInstance  # type: ignore

from rag_backend.core.models.inference.profiles import InProcessRerankerProfile
from rag_backend.core.models.retrieval_config import (
    CrossCardMetricsConfig,
    PerCardMetricsConfig,
    RetrieverConfig,
)
from rag_backend.core.ports.inference import RerankerPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.rag.retrieval.diagnostics import score_spread
from rag_backend.core.rag.retrieval.exceptions import QuoteArmNotIngestedError
from rag_backend.core.rag.retrieval.metrics import (
    hit_at_k,
    rbo_tie_aware,
    reciprocal_rank,
)
from rag_backend.core.rag.retrieval.query_processing import (
    Normalizer,
    QueryConceptExtractor,
    SynonymExpander,
)
from rag_backend.core.rag.retrieval.reranker import CrossEncoderReranker
from rag_backend.core.rag.retrieval.retrievers.retriever_protocol import (
    RetrieverProtocol,
)
from rag_backend.core.rag.retrieval.types import (
    CardDiagnostics,
    CardMetrics,
    CrossCardMetrics,
    ProcessedQuery,
    RetrievedChunk,
    RunCard,
    RunCardSummary,
    ScoredCandidate,
)

logger = logging.getLogger(__name__)


UoWFactory = Callable[[], Awaitable[UnitOfWorkPort]]


# =============================================================================
# QueryProcessingSteps -- raw text → ProcessedQuery (in three calls)
# =============================================================================


@DBOS.dbos_class()
class QueryProcessingSteps(DBOSConfiguredInstance):
    """Step view of the three query-processing engines.

    Each step body is a one-line forward to its engine. Engine sync /
    async-ness flows up: ``normalize`` and ``expand_synonyms`` are
    sync (sync engines underneath); ``extract_concepts`` is async
    (the extractor port is async). Workflow bodies call the sync
    ones without ``await``, the async one with ``await`` — matching
    the existing ingestion pattern (``validate_manifest`` sync vs.
    ``upsert_lawunit_batch`` async).
    """

    def __init__(
        self,
        normalizer: Normalizer,
        synonym_expander: SynonymExpander,
        concept_extractor: QueryConceptExtractor,
    ) -> None:
        # Positional instance_id dodges the SDK docs-disagreement on
        # the keyword name; matches LawunitSteps.
        super().__init__("retrieval.query_processing")
        self._normalizer = normalizer
        self._synonym_expander = synonym_expander
        self._concept_extractor = concept_extractor

    @DBOS.step()
    def normalize(self, raw: str) -> str:
        return self._normalizer.normalize(raw)

    @DBOS.step()
    def expand_synonyms(self, normalized: str, max_expansions: int) -> List[str]:
        return self._synonym_expander.expand(normalized, max_expansions)

    @DBOS.step()
    async def extract_concepts(self, normalized: str) -> List[str]:
        return await self._concept_extractor.extract(normalized)


# =============================================================================
# RetrievalSteps -- one step per recipe-kind dispatching to the registry
# =============================================================================


@DBOS.dbos_class()
class RetrievalSteps(DBOSConfiguredInstance):

    def __init__(self, retrievers: Mapping[str, RetrieverProtocol]) -> None:
        super().__init__("retrieval.retrieval")
        self._retrievers = dict(retrievers)

    @DBOS.step()
    async def dense_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["dense"].retrieve(pq, cfg, collection_name)
        )

    @DBOS.step()
    async def sparse_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["sparse"].retrieve(pq, cfg, collection_name)
        )

    @DBOS.step()
    async def multivector_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["multivector"].retrieve(pq, cfg, collection_name)
        )

    @DBOS.step()
    async def native_hybrid_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["native_hybrid"].retrieve(pq, cfg, collection_name)
        )

    @DBOS.step()
    async def quote_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["quote"].retrieve(pq, cfg, collection_name)
        )

    @DBOS.step()
    async def concept_anchored_graph_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["concept_anchored_graph"].retrieve(
                pq, cfg, collection_name,
            )
        )

    @DBOS.step()
    async def hybrid_rrf_retrieve(
        self,
        pq: ProcessedQuery,
        cfg: RetrieverConfig,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        return list(
            await self._retrievers["hybrid_rrf"].retrieve(pq, cfg, collection_name)
        )


# =============================================================================
# RerankerSteps -- cross-encoder rescore + reorder
# =============================================================================


@DBOS.dbos_class()
class RerankerSteps(DBOSConfiguredInstance):

    def __init__(self, reranker: CrossEncoderReranker) -> None:
        super().__init__("retrieval.reranker")
        self._reranker = reranker

    @DBOS.step()
    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        profile: InProcessRerankerProfile,
    ) -> List[RetrievedChunk]:
        return await self._reranker.rerank(
            query=query, chunks=chunks, profile=profile,
        )


# =============================================================================
# HydrationSteps -- ScoredCandidate[] → RetrievedChunk[]
# =============================================================================


@DBOS.dbos_class()
class HydrationSteps(DBOSConfiguredInstance):

    def __init__(self, uow_factory: UoWFactory) -> None:
        super().__init__("retrieval.hydration")
        self._uow_factory = uow_factory

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def hydrate(
        self, candidates: Sequence[ScoredCandidate],
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []

        unit_ids = [c.unit_id for c in candidates]
        async with await self._uow_factory() as uow:
            rows = await uow.law_units.get_by_ids(unit_ids)

        by_id = {row.id: row for row in rows}
        out: List[RetrievedChunk] = []
        for cand in candidates:
            row = by_id.get(cand.unit_id)
            if row is None:
                logger.warning(
                    "hydrate: unit_id=%r returned by a retriever but absent "
                    "from Postgres; dropping.",
                    cand.unit_id,
                )
                continue
            out.append(
                RetrievedChunk(
                    unit_id=row.id,
                    content=row.content,
                    score=cand.score,
                    unit_type=row.unit_type,
                    parent_id=row.parent_id,
                )
            )
        return out


# =============================================================================
# MetricsSteps -- per-card, cross-card, and workflow-id lookup
# =============================================================================


@DBOS.dbos_class()
class MetricsSteps(DBOSConfiguredInstance):

    def __init__(
        self,
        reranker_port: RerankerPort,
        uow_factory: UoWFactory,
        default_judge_profile: InProcessRerankerProfile,
    ) -> None:
        super().__init__("retrieval.metrics")
        self._reranker_port = reranker_port
        self._uow_factory = uow_factory
        self._default_judge_profile = default_judge_profile

    # ---- per_card -----------------------------------------------------------

    @DBOS.step()
    async def per_card(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        ranked_pool_ids: Sequence[str],
        target_unit_id: Optional[str],
        config: PerCardMetricsConfig,
    ) -> Tuple[CardMetrics, CardDiagnostics]:
        # Resolve the effective judge profile up-front so it is recorded
        # exactly once in card_metrics.judge_profile_snapshot.
        judge_profile = config.judge_profile or self._default_judge_profile

        # ---- rank metrics (target-aware, over the full pool) ----
        rank_rr: Optional[float] = None
        rank_hit: Optional[bool] = None
        if target_unit_id is not None:
            rank_rr = reciprocal_rank(target_unit_id, ranked_pool_ids)
            rank_hit = hit_at_k(target_unit_id, ranked_pool_ids, k=len(ranked_pool_ids))

        # ---- judge scores (over the top_k cut) ----
        top_1_judge: Optional[float] = None
        top_k_judges: Optional[Sequence[float]] = None
        target_judge: Optional[float] = None
        snapshot: Optional[InProcessRerankerProfile] = None

        if config.compute_judge_scores:
            snapshot = judge_profile
            if chunks:
                scores = await self._judge_pairs(
                    query=query,
                    chunk_contents=[c.content for c in chunks],
                    profile=judge_profile,
                )
                top_1_judge = scores[0] if scores else None
                top_k_judges = list(scores)
            if target_unit_id is not None:
                target_judge = await self._score_target(
                    query=query,
                    target_unit_id=target_unit_id,
                    profile=judge_profile,
                )

        # ---- diagnostics ----
        spread: Optional[float] = None
        if config.compute_score_spread and chunks:
            spread = score_spread([
                ScoredCandidate(unit_id=c.unit_id, score=c.score)
                for c in chunks
            ])

        return (
            CardMetrics(
                reciprocal_rank=rank_rr,
                hit_at_k=rank_hit,
                top_1_judge_score=top_1_judge,
                top_k_judge_scores=top_k_judges,
                target_judge_score=target_judge,
                judge_profile_snapshot=snapshot,
            ),
            CardDiagnostics(score_spread=spread),
        )

    # ---- cross_card ---------------------------------------------------------

    @DBOS.step()
    async def cross_card(
        self,
        id_card_pairs: Sequence[Tuple[str, RunCard]],
        config: CrossCardMetricsConfig,
    ) -> CrossCardMetrics:
        pairwise: dict[Tuple[str, str], float] = {}
        pairs = list(id_card_pairs)
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                wf_i, card_i = pairs[i]
                wf_j, card_j = pairs[j]
                groups_i = _tied_groups_by_score(card_i.chunks)
                groups_j = _tied_groups_by_score(card_j.chunks)
                rbo = rbo_tie_aware(groups_i, groups_j, p=config.rbo_p)
                key = (wf_i, wf_j) if wf_i < wf_j else (wf_j, wf_i)
                pairwise[key] = rbo

        best_wf_id: Optional[str] = None
        best_score: float = float("-inf")
        for wf_id, card in pairs:
            s = card.metrics.top_1_judge_score
            if s is None:
                continue
            if s > best_score:
                best_score = s
                best_wf_id = wf_id

        return CrossCardMetrics(
            pairwise_rbo=pairwise,
            summaries=_build_summaries(pairs),
            best_card_by_top_1_judge=best_wf_id,
        )

    # ---- fetch_cards_by_workflow_ids ---------------------------------------

    @DBOS.step()
    async def fetch_cards_by_workflow_ids(
        self, workflow_ids: List[str],
    ) -> List[Tuple[str, RunCard]]:
        out: List[Tuple[str, RunCard]] = []
        for wf_id in workflow_ids:
            handle = await DBOS.retrieve_workflow_async(wf_id)
            result = await handle.get_result()
            card = (
                RunCard.model_validate(result)
                if not isinstance(result, RunCard)
                else result
            )
            out.append((wf_id, card))
        return out

    # ---- private helpers (not steps) ---------------------------------------

    async def _judge_pairs(
        self,
        query: str,
        chunk_contents: Sequence[str],
        profile: InProcessRerankerProfile,
    ) -> List[float]:
        if not chunk_contents:
            return []
        scores = await self._reranker_port.rerank(
            query=query, candidates=list(chunk_contents), profile=profile,
        )
        return list(scores)

    async def _score_target(
        self,
        query: str,
        target_unit_id: str,
        profile: InProcessRerankerProfile,
    ) -> Optional[float]:
        async with await self._uow_factory() as uow:
            rows = await uow.law_units.get_by_ids([target_unit_id])
        if not rows:
            return None
        scores = await self._judge_pairs(
            query=query, chunk_contents=[rows[0].content], profile=profile,
        )
        return scores[0] if scores else None


# =============================================================================
# Pure helpers used by cross_card
# =============================================================================


def _tied_groups_by_score(chunks: Sequence[RetrievedChunk]) -> List[List[str]]:
    if not chunks:
        return []
    groups: List[List[str]] = []
    current: List[str] = [chunks[0].unit_id]
    current_score = chunks[0].score
    for c in chunks[1:]:
        if c.score == current_score:
            current.append(c.unit_id)
        else:
            groups.append(current)
            current = [c.unit_id]
            current_score = c.score
    groups.append(current)
    return groups


def _build_summaries(
    id_card_pairs: Sequence[Tuple[str, RunCard]],
) -> Mapping[str, RunCardSummary]:
    return {
        wf_id: RunCardSummary(
            workflow_id=wf_id,
            recipe_name=card.recipe_snapshot.recipe_name,
            query=card.query,
            cache_key=card.shared.cache_key,
        )
        for wf_id, card in id_card_pairs
    }


# =============================================================================
# CacheRecordSteps -- QuOTE-arm precondition probe
# =============================================================================


@DBOS.dbos_class()
class CacheRecordSteps(DBOSConfiguredInstance):

    def __init__(self, uow_factory: UoWFactory) -> None:
        super().__init__("retrieval.cache_records")
        self._uow_factory = uow_factory

    @DBOS.step()
    async def assert_quote_arm_ingested(self, cache_key: str) -> None:
        async with await self._uow_factory() as uow:
            record = await uow.cache_records.get_by_cache_key(cache_key)
        if record is None or record.questions_embedded_at is None:
            raise QuoteArmNotIngestedError(cache_key=cache_key)


# =============================================================================
# LabelsSteps -- (query, target) label write
# =============================================================================


@DBOS.dbos_class()
class LabelsSteps(DBOSConfiguredInstance):

    def __init__(self, uow_factory: UoWFactory) -> None:
        super().__init__("retrieval.labels")
        self._uow_factory = uow_factory

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def record_label(
        self,
        normalized_query: str,
        raw_query: str,
        target_unit_id: str,
        workflow_id: str,
        recipe_name: str,
        relevance: int = 1,
    ) -> None:
        async with await self._uow_factory() as uow:
            await uow.labels.record_label(
                normalized_query=normalized_query,
                target_unit_id=target_unit_id,
                raw_query=raw_query,
                workflow_id=workflow_id,
                recipe_name=recipe_name,
                relevance=relevance,
            )
            await uow.commit()