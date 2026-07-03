"""DBOS step layer for the ingestion stage.
"""
import asyncio
import hashlib
import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from dbos import DBOS, DBOSConfiguredInstance # type: ignore

from rag_backend.config.paths import CORPUS_DIR, CORPUS_MANIFEST, ONTOLOGY_PATH
from rag_backend.core.models.cache_record import CacheRecordResponse
from rag_backend.core.models.corpus_manifest import CorpusManifest
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.task_configs import ClusteringProfile, QuOTEConfig
from rag_backend.core.models.law_unit import LawUnitCreate
from rag_backend.core.models.ontology import Ontology
from rag_backend.core.models.unit_type import UnitType
from rag_backend.core.ports.graph import GraphPort
from rag_backend.core.ports.inference import EmbeddingPort, ExtractionPort
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.ports.vector import VectorStorePort
from rag_backend.core.rag.ingestion.concept_extractor import ConceptExtractor
from rag_backend.core.rag.ingestion.concept_resolver import ConceptResolver, ConceptResult
from rag_backend.core.rag.ingestion.enrichment_dto import (
    GeneratedQuestions,
    UnitContentEmbedding,
    UnitQuestionEmbeddings,
)
from rag_backend.core.rag.ingestion.graph_dto import (
    GraphPayload,
    LawUnitNode,
    PartOfEdge,
    RawConcept,
)
from rag_backend.core.rag.ingestion.late_chunker import LateChunker
from rag_backend.core.rag.ingestion.manifest_validator import ManifestValidator
from rag_backend.core.rag.ingestion.reference_extractor import ReferenceExtractor
from rag_backend.core.rag.ingestion.unit_enricher import EnricherService
from rag_backend.core.rag.ingestion.unit_parser import TrafficCodeParser
from rag_backend.core.rag.normalization import normalize
from rag_backend.core.rag.walks.coordinator import Walks
from rag_backend.core.rag.walks.types import WalkSpec

logger = logging.getLogger(__name__)


# =============================================================================
# Module-level steps -- dep-free, take data only
# =============================================================================


@DBOS.step()
def validate_manifest() -> Tuple[str, List[str]]:
    if not CORPUS_MANIFEST.exists():
        raise FileNotFoundError(
            f"Corpus manifest not found at {CORPUS_MANIFEST}. "
            f"Author one with `python tools/snapshot_corpus.py` before "
            f"running ingestion."
        )

    with open(CORPUS_MANIFEST, "r", encoding="utf-8") as f:
        data = json.load(f)

    manifest = CorpusManifest.model_validate(data)

    if not CORPUS_DIR.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {CORPUS_DIR}"
        )

    actual_hashes: dict[str, str] = {}
    for file_name in manifest.files:
        file_path = CORPUS_DIR / file_name
        if file_path.is_file():
            actual_hashes[file_name] = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()

    # Pure domain validation (Fail-Fast) -- raises ManifestDriftError on drift.
    ManifestValidator.verify(manifest, actual_hashes)
    logger.info(
        f"Manifest '{manifest.corpus_id}' "
        f"(version: {manifest.version_hash}) validated successfully."
    )

    file_paths = [
        str((CORPUS_DIR / f_name).absolute()) for f_name in manifest.files
    ]

    return manifest.version_hash, file_paths


@DBOS.step()
def load_ontology() -> Ontology:
    """Load and validate the ontology JSON into a typed `Ontology`."""
    with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Ontology.model_validate(data)


_ENCODINGS = ["utf-8-sig", "iso-8859-2", "cp1252", "utf-8"]


def _load_corpus_lines(file_path: str) -> List[str]:
    for enc in _ENCODINGS:
        try:
            with open(file_path, "r", encoding=enc, newline=None) as f:
                lines: List[str] = []
                for line in f.readlines():
                    clean_line = line.strip("\r\n ")
                    if clean_line:
                        lines.append(normalize(clean_line))
                return lines
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Encoding failed for {file_path}")


@DBOS.step()
def parse_lawunit_files(file_paths: List[str]) -> List[LawUnitCreate]:
    all_units: List[LawUnitCreate] = []
    for file_path in file_paths:
        try:
            lines = _load_corpus_lines(file_path)
            parser = TrafficCodeParser()
            all_units.extend(parser.parse(lines))
        except Exception as e:
            logger.warning(f"Failed to parse {file_path}: {e}. Skipping.")
    logger.info(f"Parsed {len(all_units)} units from {len(file_paths)} files")
    return all_units


# =============================================================================
# LawunitSteps -- Postgres-side LawUnit reads/writes
# =============================================================================


@DBOS.dbos_class()
class LawunitSteps(DBOSConfiguredInstance):
    """Postgres-side `LawUnit` step methods.

    The thin tier: one adapter dependency, two step methods that read
    or write rows through the Unit of Work (ADR-0003).
    """

    def __init__(
        self,
        uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
    ) -> None:
        super().__init__("ingestion.lawunits")
        self._uow_factory = uow_factory

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def upsert_lawunit_batch(self, batch: List[LawUnitCreate]) -> List[str]:
        """Upsert a batch of `LawUnit` rows to Postgres, return their unit_ids."""
        if not batch:
            return []

        async with await self._uow_factory() as uow:
            await uow.law_units.bulk_upsert(batch)
            await uow.commit()

        unit_ids = [u.id for u in batch]
        logger.info(f"Upserted {len(unit_ids)} LawUnit rows")
        return unit_ids

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def hydrate_units(self, unit_ids: List[str]) -> List[LawUnitCreate]:
        if not unit_ids:
            return []

        async with await self._uow_factory() as uow:
            rows = await uow.law_units.get_by_ids(unit_ids)
            units = [LawUnitCreate.model_validate(unit) for unit in rows]

        if len(units) != len(unit_ids):
            gap = len(unit_ids) - len(units)
            logger.warning(
                f"hydrate_units: {gap} of {len(unit_ids)} unit_ids did not exist "
                f"in Postgres. Continuing with {len(units)} hydrated units."
            )
        return units


# =============================================================================
# VectorSteps -- Qdrant + cache-record lifecycle + enricher
# =============================================================================


@DBOS.dbos_class()
class VectorSteps(DBOSConfiguredInstance):

    def __init__(
        self,
        uow_factory: Callable[[], Awaitable[UnitOfWorkPort]],
        vector_store: VectorStorePort,
        enricher: EnricherService,
        walks: Walks,
        late_chunker: LateChunker,
    ) -> None:
        super().__init__("ingestion.vectors")
        self._uow_factory = uow_factory
        self._vector_store = vector_store
        self._enricher = enricher
        self._walks = walks
        self._late_chunker = late_chunker

    # ---- Qdrant collection management ----

    @DBOS.step()
    async def collection_exists(self, collection_name: str) -> bool:
        """True if a Qdrant collection with this name already exists."""
        return await self._vector_store.collection_exists(collection_name)

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def initialize_qdrant_collection(
        self,
        profiles: List[VectorStrategyConfig],
        collection_name: str,
    ) -> None:
        """Create-or-reset a Qdrant collection with the schema for these profiles."""
        await self._vector_store.initialize_collection(
            profiles=profiles, collection_name=collection_name
        )

    # ---- cache-record lifecycle ----

    @DBOS.step()
    async def consult_cache_record(self, cache_key: str) -> Optional[CacheRecordResponse]:
        """Look up the cache record for a cache_key. Returns None if absent."""
        async with await self._uow_factory() as uow:
            return await uow.cache_records.get_by_cache_key(cache_key)

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def touch_cache_record_last_used(self, cache_key: str) -> None:
        """Update `last_used_at` to now on the cache record. GC accounting."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.touch_last_used(cache_key)
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def start_cache_record(
        self,
        cache_key: str,
        collection_name: str,
        corpus_version: str,
        config_snapshot: Dict[str, Any],
        profile_names: List[str],
    ) -> None:
        """Create-or-touch the cache record row and flip status to IN_PROGRESS."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.start_run(
                cache_key=cache_key,
                collection_name=collection_name,
                corpus_version=corpus_version,
                config_snapshot=config_snapshot,
                profile_names=profile_names,
            )
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def mark_arm_completed(self, cache_key: str, arm: str) -> None:
        """Stamp the per-arm completion timestamp on the cache record."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.mark_arm_completed(cache_key, arm)
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def complete_cache_record(self, cache_key: str, unit_count: int) -> None:
        """Mark the cache record as completed and record unit_count."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.complete_run(cache_key, unit_count=unit_count)
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def mark_run_failed(self, cache_key: str) -> None:
        """Mark the cache record as FAILED. Called from a workflow's except clause.

        Defensive log-and-swallow on the inner write: a compensation-
        write failure must not mask the original ingestion exception
        the workflow is about to re-raise. See SL-0009.
        """
        try:
            async with await self._uow_factory() as uow:
                await uow.cache_records.fail_run(cache_key)
                await uow.commit()
            logger.info("Cache record %s marked FAILED.", cache_key[:12])
        except Exception as comp_err:  # noqa: BLE001 -- SL-0009
            logger.error(
                "Compensation write failed for cache_key=%s: %s. "
                "The original ingestion error is being re-raised by the caller.",
                cache_key[:12], comp_err,
            )

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def increment_failed_repair_count(self, cache_key: str) -> None:
        """Increment the failed-repair counter on the cache record."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.increment_failed_repair_count(cache_key)
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def reset_failed_repair_count(self, cache_key: str) -> None:
        """Reset the failed-repair counter to 0 on the cache record."""
        async with await self._uow_factory() as uow:
            await uow.cache_records.reset_failed_repair_count(cache_key)
            await uow.commit()

    # ---- question arm (LLM generation + Postgres write/read) ----

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def generate_questions(
        self,
        units: List[LawUnitCreate],
        quote_config: QuOTEConfig,
        cache_key: str,
    ) -> List[GeneratedQuestions]:
        """Generate QuOTE hypothetical questions for a batch of units.
        """
        if not units:
            return []
        generated = await self._enricher.generate_questions_batch(units, quote_config)

        skipped_unit_ids = [g.unit.id for g in generated if not g.questions]
        if skipped_unit_ids:
            exclusions = [
                (cache_key, arm, unit_id, "structural_header_skip")
                for unit_id in skipped_unit_ids
                for arm in ("questions_generated", "questions_embedded")
            ]
            async with await self._uow_factory() as uow:
                await uow.cache_records.record_arm_exclusions(exclusions)
                await uow.commit()

        return generated

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def write_hypothetical_questions(
        self,
        generated: List[GeneratedQuestions],
    ) -> None:
        """Wipe-and-replace the hypothetical questions in Postgres."""
        if not generated:
            return

        async with await self._uow_factory() as uow:
            await uow.law_units.write_hypothetical_questions(generated)
            await uow.commit()

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def read_hypothetical_questions(
        self,
        units: List[LawUnitCreate],
    ) -> List[GeneratedQuestions]:
        """Read existing hypothetical questions for these units from Postgres."""
        if not units:
            return []

        async with await self._uow_factory() as uow:
            return await uow.law_units.read_hypothetical_questions(units)

    # ---- embedding (independent per arm) ----

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def embed_content(
        self,
        units: List[LawUnitCreate],
        profiles: List[VectorStrategyConfig],
    ) -> List[UnitContentEmbedding]:
        """Embed the content text of each unit under each profile."""
        if not units:
            return []
        return await self._enricher.embed_content_batch(units, profiles)

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def late_chunk_batch(
        self,
        units: List[LawUnitCreate],
        walk_spec: WalkSpec,
        profile: VectorStrategyConfig,
        cache_key: str,
    ) -> List[UnitContentEmbedding]:
        """Produce contextual late-chunked content embeddings for a batch.
        """
        if not units:
            return []

        _STRUCTURAL_HEADER_TYPES = {UnitType.CHAPTER, UnitType.SECTION}
        eligible: List[LawUnitCreate] = []
        exclusions: List[Tuple[str, str, str, str]] = []
        for u in units:
            if u.unit_type in _STRUCTURAL_HEADER_TYPES:
                exclusions.append(
                    (cache_key, "content_embedded", u.id, "structural_header_skip")
                )
            else:
                eligible.append(u)

        if not eligible:
            if exclusions:
                async with await self._uow_factory() as uow:
                    await uow.cache_records.record_arm_exclusions(exclusions)
                    await uow.commit()
            return []

        # Walks in parallel. SeedNotInGraphError / WalkTooLargeError
        # propagate -- structural problems the batch cannot recover from.
        walks_per_seed = await asyncio.gather(*[
            self._walks.walk(u.id, walk_spec) for u in eligible
        ])

        union_ids: List[str] = []
        seen: set[str] = set()
        for walked in walks_per_seed:
            for w in walked:
                if w.unit_id not in seen:
                    seen.add(w.unit_id)
                    union_ids.append(w.unit_id)
        async with await self._uow_factory() as uow:
            rows = await uow.law_units.get_by_ids(union_ids)
        contents: Dict[str, str] = {row.id: row.content for row in rows}

        semaphore = asyncio.Semaphore(profile.max_threads)

        async def _chunk_one(
            seed: LawUnitCreate,
            walked: Any,
        ) -> Optional[UnitContentEmbedding]:
            async with semaphore:
                try:
                    return await self._late_chunker.chunk(
                        seed=seed,
                        walked=walked,
                        contents=contents,
                        profile=profile,
                    )
                except LateChunker.RECOVERABLE_PER_SEED as e:
                    # MacroTextOverflowError carries (unit_id, model,
                    # token_count, max_tokens).
                    exclusions.append(
                        (cache_key, "content_embedded", e.unit_id, "macro_text_overflow")
                    )
                    logger.info(
                        "Late chunk overflow for unit=%s: %s tokens > %s max. "
                        "Skipping seed; rest of batch continues.",
                        e.unit_id, e.token_count, e.max_tokens,
                    )
                    return None
                except Exception as e:
                    # Force the traceback into the logs before gather aborts.
                    logger.error(f"FATAL PYTORCH CRASH: {e}", exc_info=True)
                    raise

        results = await asyncio.gather(*[
            _chunk_one(seed, walked)
            for seed, walked in zip(eligible, walks_per_seed)
        ])
        embeddings: List[UnitContentEmbedding] = [r for r in results if r is not None]

        # One UoW for both exclusion sources (structural + overflow).
        # Idempotent on replay via composite PK + ON CONFLICT DO NOTHING.
        if exclusions:
            async with await self._uow_factory() as uow:
                await uow.cache_records.record_arm_exclusions(exclusions)
                await uow.commit()

        return embeddings

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def embed_questions(
        self,
        generated: List[GeneratedQuestions],
        profiles: List[VectorStrategyConfig],
    ) -> List[UnitQuestionEmbeddings]:
        """Embed each question text under each profile."""
        if not generated:
            return []
        return await self._enricher.embed_questions_batch(generated, profiles)

    # ---- Qdrant upsert (independent per arm) ----

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def upsert_content_points(
        self,
        embeddings: List[UnitContentEmbedding],
        collection_name: str,
    ) -> None:
        """Upsert content-points into the named Qdrant collection."""
        if not embeddings:
            return
        await self._vector_store.upsert_content_points(
            embeddings, collection_name=collection_name
        )

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def upsert_question_points(
        self,
        embeddings: List[UnitQuestionEmbeddings],
        collection_name: str,
    ) -> None:
        """Upsert question-points into the named Qdrant collection."""
        if not embeddings:
            return
        await self._vector_store.upsert_question_points(
            embeddings, collection_name=collection_name
        )


# =============================================================================
# GraphSteps -- Neo4j writes, concept extraction + resolution
# =============================================================================


@DBOS.dbos_class()
class GraphSteps(DBOSConfiguredInstance):
    """Graph-arm step methods.
    """

    def __init__(
        self,
        reference_extractor: ReferenceExtractor,
        extractor: ExtractionPort,
        embedder: EmbeddingPort,
        graph_repository: GraphPort,
    ) -> None:
        super().__init__("ingestion.graph")
        self._reference_extractor = reference_extractor
        self._extractor = extractor
        self._embedder = embedder
        self._graph_repository = graph_repository

    @DBOS.step()
    async def extract_deterministic_payload(
        self,
        units: List[LawUnitCreate],
    ) -> GraphPayload:
        """Build the structural skeleton of the graph payload from units alone.
        """
        if not units:
            return GraphPayload()

        payload = GraphPayload()
        for unit in units:
            payload.law_units.append(LawUnitNode(id=unit.id, unit_type=unit.unit_type))
            if unit.parent_id:
                payload.part_of_edges.append(
                    PartOfEdge(child_id=unit.id, parent_id=unit.parent_id)
                )

            ref_result = self._reference_extractor.extract_references(unit.id, unit.content)
            payload.reference_edges.extend(ref_result.internal_edges)
            payload.external_laws.extend(ref_result.external_nodes)
            payload.refers_to_external_edges.extend(ref_result.external_edges)

        return payload

    @DBOS.step(retries_allowed=True, max_attempts=1)
    async def extract_semantic_concepts(
        self,
        units: List[LawUnitCreate],
        ontology: Ontology,
    ) -> List[RawConcept]:
        """Run GLiNER over the units' content to extract candidate concepts.
        """
        if not units:
            return []

        concept_extractor = ConceptExtractor(self._extractor, ontology)
        return await concept_extractor.extract_batch(units)

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def cluster_concepts(
        self,
        raw_concepts: List[RawConcept],
        embedding_profile: VectorStrategyConfig,
        clustering_profile: ClusteringProfile,
    ) -> ConceptResult:
        """Cluster raw concepts into ConceptNodes via HDBSCAN.
        """
        if not raw_concepts:
            return ConceptResult()

        resolver = ConceptResolver(self._embedder, embedding_profile, clustering_profile)
        return await resolver.resolve_concepts(raw_concepts)

    @DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0, backoff_rate=2.0)
    async def upsert_graph_payload(
        self,
        payload: GraphPayload,
        version_hash: str,
    ) -> None:
        """Write the assembled graph payload to Neo4j, stamped with the corpus version.
        """
        await self._graph_repository.upsert_payload(payload, corpus_version=version_hash)

    @DBOS.step(retries_allowed=True, max_attempts=2, interval_seconds=2.0, backoff_rate=5.0)
    async def sweep_stale_lawunits(self, current_version: str) -> int:
        """Delete LawUnit nodes whose corpus_version != current_version.
        """
        return await self._graph_repository.sweep_stale_lawunits(current_version)