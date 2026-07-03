"""DBOS workflow layer for the ingestion stage.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from dbos import DBOS # type: ignore

from rag_backend.core.models.cache_key import compute_cache_key, derive_collection_name
from rag_backend.core.models.run_config import (
    GraphConfig,
    LawunitConfig,
    RunConfig,
    SharedConfig,
    VectorConfig,
)
from rag_backend.core.rag.ingestion.resume_policy import ArmRequest, resolve_arm_plan
from rag_backend.service_layer.orchestrators.ingestion.bundle import IngestionBundle
from rag_backend.service_layer.orchestrators.ingestion.payloads import decode_config
from rag_backend.service_layer.orchestrators.ingestion.steps import (
    load_ontology,
    parse_lawunit_files,
    validate_manifest,
)

if TYPE_CHECKING:
    from rag_backend.service_layer.orchestrators.bundle import WorkerBundle

logger = logging.getLogger(__name__)


# =============================================================================
# Bundle binding
# =============================================================================


_bundle: Optional[IngestionBundle] = None
_worker_bundle: Optional["WorkerBundle"] = None


def bind_bundle(bundle: IngestionBundle) -> None:
    global _bundle
    if _bundle is not None:
        raise RuntimeError(
            "bind_bundle() called twice for the ingestion stage. "
            "The worker composition root must bind the bundle exactly "
            "once at boot, before launch_dbos(). Re-binding while "
            "workflows are registered would silently swap an active "
            "bundle out from under in-flight workflows."
        )
    _bundle = bundle


def bind_worker_bundle(bundle: "WorkerBundle") -> None:
    global _worker_bundle
    if _worker_bundle is not None:
        raise RuntimeError(
            "bind_worker_bundle() called twice for the ingestion stage."
        )
    _worker_bundle = bundle


_UNBOUND_MSG = (
    "Ingestion workflow invoked before bind_bundle() ran. "
    "The worker composition root must call "
    "orchestrators.bundle.bind_all(WorkerBundle) before DBOS.launch()."
)
_UNBOUND_WORKER_MSG = (
    "full_ingest invoked before bind_worker_bundle() ran. "
    "The worker composition root must call bind_all() at boot."
)


# =============================================================================
# Workflow 1 -- ingest_lawunits
# =============================================================================


@DBOS.workflow()
async def ingest_lawunits(
    config_json: Dict[str, Any],
) -> tuple:
    config = decode_config(LawunitConfig, config_json)
    assert _bundle is not None, _UNBOUND_MSG
    bundle = _bundle

    version_hash, file_paths = validate_manifest()
    if not file_paths:
        return version_hash, []

    all_units = parse_lawunit_files(file_paths)
    if not all_units:
        return version_hash, []

    all_unit_ids: List[str] = []
    for i in range(0, len(all_units), config.batch_size):
        batch = all_units[i:i + config.batch_size]
        batch_ids = await bundle.lawunits.upsert_lawunit_batch(batch)
        all_unit_ids.extend(batch_ids)

    return version_hash, all_unit_ids


# =============================================================================
# Per-arm helpers
# =============================================================================


async def _run_content_arm(
    bundle: IngestionBundle,
    batches: List[Any],
    profiles: List[Any],
    walk_spec: Any,
    collection_name: str,
    cache_key: str,
) -> None:
    standard_profiles = [p for p in profiles if p.provider != "transformers"]
    late_chunking_profiles = [p for p in profiles if p.provider == "transformers"]
    # At most one by SL-0008.
    late_chunking_profile = late_chunking_profiles[0] if late_chunking_profiles else None

    if late_chunking_profile is not None and walk_spec is None:
        # Resolution layer should have produced a walk_spec when a
        # transformers profile is in the suite.
        raise RuntimeError(
            "Late-chunking profile present but walk_spec is None. "
            "resolve_vector_config should have produced one."
        )

    # Standard branch: one embed call per batch, every profile in
    # parallel inside the enricher.
    if standard_profiles:
        standard_per_batch = await asyncio.gather(*[
            bundle.vectors.embed_content(batch, standard_profiles)
            for batch in batches
        ])
    else:
        standard_per_batch = [[] for _ in batches]

    # Late-chunking branch: one step per batch, one forward pass per
    # eligible seed inside the step.
    if late_chunking_profile is not None:
        late_per_batch = await asyncio.gather(*[
            bundle.vectors.late_chunk_batch(
                batch, walk_spec, late_chunking_profile, cache_key,
            )
            for batch in batches
        ])
    else:
        late_per_batch = [[] for _ in batches]

    merged_per_batch = [
        _merge_content_embeddings(std, late)
        for std, late in zip(standard_per_batch, late_per_batch)
    ]

    await asyncio.gather(*[
        bundle.vectors.upsert_content_points(emb, collection_name)
        for emb in merged_per_batch
    ])
    await bundle.vectors.mark_arm_completed(cache_key, "content_embedded")


def _merge_content_embeddings(
    standard: List[Any],
    late: List[Any],
) -> List[Any]:
    from rag_backend.core.models.inference.vectors import NamedVectors
    from rag_backend.core.rag.ingestion.enrichment_dto import UnitContentEmbedding

    if not late:
        return list(standard)
    if not standard:
        return list(late)

    by_id_late = {e.unit.id: e for e in late}
    out: List[Any] = []
    for std in standard:
        late_extra = by_id_late.pop(std.unit.id, None)
        if late_extra is None:
            out.append(std)
            continue
        if (
            std.vectors.dense_vector is not None
            and late_extra.vectors.dense_vector is not None
        ):
            raise RuntimeError(
                f"SL-0008 invariant violated: unit {std.unit.id!r} has "
                f"dense_vector from both the standard and the late-chunking "
                f"branch. The at-most-one-profile-per-output_kind validator "
                f"should have rejected the profile suite at resolution time."
            )
        merged_vectors = NamedVectors(
            multivector=std.vectors.multivector,
            dense_vector=(
                std.vectors.dense_vector
                if std.vectors.dense_vector is not None
                else late_extra.vectors.dense_vector
            ),
            sparse_vector=std.vectors.sparse_vector,
        )
        out.append(UnitContentEmbedding(unit=std.unit, vectors=merged_vectors))

    # Any late entries whose units weren't in `standard` (e.g.,
    # late-chunking-only profile suite). Emit as-is.
    out.extend(by_id_late.values())
    return out


async def _run_question_arm(
    bundle: IngestionBundle,
    batches: List[Any],
    profiles: List[Any],
    quote_config: Any,
    collection_name: str,
    cache_key: str,
    regenerate: bool,
    embed: bool,
) -> None:
    if regenerate and not embed:
        raise ValueError(
            "Disallowed combination: regenerate=True with embed=False. "
            "Regenerated questions must be embedded or they desync from Qdrant."
        )
    if not regenerate and not embed:
        return

    if regenerate:
        generated_batches = await asyncio.gather(*[
            bundle.vectors.generate_questions(batch, quote_config, cache_key) for batch in batches
        ])
        await asyncio.gather(*[
            bundle.vectors.write_hypothetical_questions(gen) for gen in generated_batches
        ])
        await bundle.vectors.mark_arm_completed(cache_key, "questions_generated")
    else:
        generated_batches = await asyncio.gather(*[
            bundle.vectors.read_hypothetical_questions(batch) for batch in batches
        ])

    question_embeddings = await asyncio.gather(*[
        bundle.vectors.embed_questions(gen, profiles) for gen in generated_batches
    ])
    await asyncio.gather(*[
        bundle.vectors.upsert_question_points(emb, collection_name)
        for emb in question_embeddings
    ])
    await bundle.vectors.mark_arm_completed(cache_key, "questions_embedded")


# =============================================================================
# Workflow 2 -- ingest_vectors
# =============================================================================


@DBOS.workflow()
async def ingest_vectors(
    config_json: Dict[str, Any],
    unit_ids: List[str],
    shared_json: Dict[str, Any],
) -> None:
    config = decode_config(VectorConfig, config_json)
    shared = decode_config(SharedConfig, shared_json)
    if shared.version_hash is None:
        raise ValueError("ingest_vectors: shared.version_hash is required.")

    assert _bundle is not None, _UNBOUND_MSG
    bundle = _bundle

    if config.regenerate_questions and not config.embed_questions_arm:
        raise ValueError(
            "Disallowed combination: regenerate_questions=True with "
            "embed_questions_arm=False. Regenerated questions must be "
            "embedded or they desync from Qdrant."
        )
    if not (
        config.regenerate_questions
        or config.embed_content_arm
        or config.embed_questions_arm
    ):
        logger.info("ingest_vectors invoked with no arms enabled; returning.")
        return

    units = await bundle.lawunits.hydrate_units(unit_ids)
    if not units:
        return

    cache_key = compute_cache_key(
        profiles=config.profiles,
        quote_config=config.quote_config,
        version_hash=shared.version_hash,
        walk_spec=config.walk_spec,
    )
    collection_name = derive_collection_name(cache_key, bundle.collection_name_prefix)

    record = await bundle.vectors.consult_cache_record(cache_key)
    if record is not None:
        await bundle.vectors.touch_cache_record_last_used(cache_key)

    plan = resolve_arm_plan(
        request=ArmRequest(
            regenerate_questions=config.regenerate_questions,
            embed_content=config.embed_content_arm,
            embed_questions=config.embed_questions_arm,
        ),
        record=record,
        force=config.force,
    )
    if plan.is_noop:
        logger.info(
            "Cache hit (cache_key=%s): every requested arm already complete. "
            "Returning without re-running.", cache_key[:12],
        )
        return

    eff_regen = plan.regenerate_questions
    eff_content = plan.embed_content
    eff_q_embed = plan.embed_questions

    config_snapshot = {
        "profiles": [p.model_dump(mode="json", exclude_none=True) for p in config.profiles],
        "quote": config.quote_config.model_dump(mode="json", exclude_none=True),
        "walk_spec": (
            config.walk_spec.model_dump(mode="json", exclude_none=True)
            if config.walk_spec is not None
            else None
        ),
    }
    await bundle.vectors.start_cache_record(
        cache_key=cache_key,
        collection_name=collection_name,
        corpus_version=shared.version_hash,
        config_snapshot=config_snapshot,
        profile_names=config.profile_names,
    )

    try:
        if not await bundle.vectors.collection_exists(collection_name):
            await bundle.vectors.initialize_qdrant_collection(config.profiles, collection_name)

        batches = [
            units[i:i + config.batch_size]
            for i in range(0, len(units), config.batch_size)
        ]

        if eff_content:
            await _run_content_arm(
                bundle=bundle,
                batches=batches,
                profiles=config.profiles,
                walk_spec=config.walk_spec,
                collection_name=collection_name,
                cache_key=cache_key,
            )

        await _run_question_arm(
            bundle=bundle,
            batches=batches,
            profiles=config.profiles,
            quote_config=config.quote_config,
            collection_name=collection_name,
            cache_key=cache_key,
            regenerate=eff_regen,
            embed=eff_q_embed,
        )

        await bundle.vectors.complete_cache_record(cache_key, unit_count=len(units))
    except Exception:
        await bundle.vectors.mark_run_failed(cache_key)
        raise


# =============================================================================
# Workflow 3 -- upsert_vectors_by_name
# =============================================================================


@DBOS.workflow()
async def upsert_vectors_by_name(
    config_json: Dict[str, Any],
    unit_ids: List[str],
    collection_name: str,
    shared_json: Dict[str, Any],
) -> None:
    config = decode_config(VectorConfig, config_json)
    shared = decode_config(SharedConfig, shared_json)
    if shared.cache_key is None:
        raise ValueError("upsert_vectors_by_name: shared.cache_key is required.")
    cache_key = shared.cache_key

    assert _bundle is not None, _UNBOUND_MSG
    bundle = _bundle

    if config.regenerate_questions and not config.embed_questions_arm:
        raise ValueError(
            "Disallowed combination: regenerate_questions=True with "
            "embed_questions_arm=False. Regenerated questions must be "
            "embedded or they desync from Qdrant."
        )
    if not (
        config.regenerate_questions
        or config.embed_content_arm
        or config.embed_questions_arm
    ):
        logger.info(
            "upsert_vectors_by_name invoked with no arms enabled; returning."
        )
        return

    units = await bundle.lawunits.hydrate_units(unit_ids)
    if not units:
        return

    record = await bundle.vectors.consult_cache_record(cache_key)
    if record is None:
        raise ValueError(
            f"No cache record found for cache_key={cache_key[:12]}. "
            f"upsert_vectors_by_name operates only on records that "
            f"already exist; use ingest_vectors for fresh ingestion."
        )

    if not await bundle.vectors.collection_exists(collection_name):
        raise ValueError(
            f"Collection {collection_name} does not exist. Repair requires "
            f"an existing collection; use --evict-instead to drop the "
            f"record and re-ingest from scratch."
        )

    try:
        batches = [
            units[i:i + config.batch_size]
            for i in range(0, len(units), config.batch_size)
        ]

        if config.embed_content_arm:
            await _run_content_arm(
                bundle=bundle,
                batches=batches,
                profiles=config.profiles,
                walk_spec=config.walk_spec,
                collection_name=collection_name,
                cache_key=cache_key,
            )

        await _run_question_arm(
            bundle=bundle,
            batches=batches,
            profiles=config.profiles,
            quote_config=config.quote_config,
            collection_name=collection_name,
            cache_key=cache_key,
            regenerate=config.regenerate_questions,
            embed=config.embed_questions_arm,
        )

        await bundle.vectors.touch_cache_record_last_used(cache_key)
        await bundle.vectors.reset_failed_repair_count(cache_key)
    except Exception:
        try:
            await bundle.vectors.increment_failed_repair_count(cache_key)
        except Exception as inc_err:
            logger.error(
                "Failed to increment failed_repair_count for cache_key=%s: %s",
                cache_key[:12], inc_err,
            )
        raise


# =============================================================================
# Workflow 4 -- ingest_graph
# =============================================================================


@DBOS.workflow()
async def ingest_graph(
    config_json: Dict[str, Any],
    unit_ids: List[str],
    shared_json: Dict[str, Any],
) -> None:
    config = decode_config(GraphConfig, config_json)
    shared = decode_config(SharedConfig, shared_json)
    if shared.version_hash is None:
        raise ValueError("ingest_graph: shared.version_hash is required.")

    assert _bundle is not None, _UNBOUND_MSG
    bundle = _bundle

    units = await bundle.lawunits.hydrate_units(unit_ids)
    if not units:
        return

    ontology = load_ontology()

    deterministic_payload, raw_concepts = await asyncio.gather(
        bundle.graph.extract_deterministic_payload(units),
        bundle.graph.extract_semantic_concepts(units, ontology),
    )

    cluster_result = await bundle.graph.cluster_concepts(
        raw_concepts, config.embedding_profile, config.clustering_profile
    )

    deterministic_payload.concepts.extend(cluster_result.concepts)
    deterministic_payload.categories.extend(cluster_result.categories)
    deterministic_payload.mentions_edges.extend(cluster_result.mentions_edges)
    deterministic_payload.belongs_to_edges.extend(cluster_result.belongs_to_edges)

    await bundle.graph.upsert_graph_payload(deterministic_payload, shared.version_hash)
    await bundle.graph.sweep_stale_lawunits(shared.version_hash)


# =============================================================================
# Workflow 5 -- full_ingest
# =============================================================================


@DBOS.workflow()
async def full_ingest(config_json: Dict[str, Any]) -> None:
    config = decode_config(RunConfig, config_json)
    assert _worker_bundle is not None, _UNBOUND_WORKER_MSG
    lifecycle = _worker_bundle.inference_lifecycle.lifecycle

    version_hash, unit_ids = await ingest_lawunits(
        config.lawunit.model_dump(mode="json", exclude_none=True)
    )
    if not unit_ids:
        return

    shared = SharedConfig(version_hash=version_hash)
    shared_json = shared.model_dump(mode="json", exclude_none=True)

    await ingest_graph(
        config.graph.model_dump(mode="json", exclude_none=True),
        unit_ids,
        shared_json,
    )

    # Boundary 1 (graph → vector): vector stage doesn't reuse any
    # graph-stage model. Empty keep-set. SL-0007.
    await lifecycle.release_models_not_in(set())

    await ingest_vectors(
        config.vector.model_dump(mode="json", exclude_none=True),
        unit_ids,
        shared_json,
    )

    # Boundary 2 (end-of-run): evict everything. SL-0007.
    await lifecycle.release_models_not_in(set())