"""Retrieval-stage configuration assembler.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from rag_backend.config.catalog.retrieval_recipes import (
    NAMED_RECIPES,
    UnknownRecipeError,
)
from rag_backend.config.catalog.rerankers import (
    NAMED_RERANKERS,
    UnknownRerankerError,
)
from rag_backend.core.models.inference.profiles import InProcessRerankerProfile
from rag_backend.core.models.retrieval_config import (
    PerCardMetricsConfig,
    QueryProcessingConfig,
    RerankerConfig,
    RetrievalConfig,
    RetrieverConfig,
    SharedRetrievalConfig,
)
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import (
    FieldProvenance,
    ProvenanceTree,
    Source,
)
from rag_backend.resolution.slot_overlay import overlay_slots


# =============================================================================
# Override-grammar whitelist
# =============================================================================

_VALID_PARAMS_BY_KIND: Dict[str, Set[str]] = {
    "dense": {"profile", "rrf_k"},
    "sparse": {"profile"},
    "multivector": {"profile", "max_appended_expansions"},
    "quote": {"profile", "top_n_multiplier"},
    "native_hybrid": {"fusion"},
    "concept_anchored_graph": {"walk_spec"},
    "hybrid_rrf": {"k"},
}

_RECOGNIZED_TOP_LEVEL = {
    "retriever", "reranker", "per_card_metrics", "query_processing",
}

_VALID_RETRIEVER_KEYS = {"top_n", "top_k", "params"}
_VALID_RERANKER_KEYS = {"reranker_profile"}
_FORBIDDEN_INDEXED_LIST_KEYS = {"children", "profiles"}


# =============================================================================
# Reranker-profile leaf composer
# =============================================================================


def resolve_reranker_profile(
    name: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> InProcessRerankerProfile:
    if name not in NAMED_RERANKERS:
        raise UnknownRerankerError(
            f"Unknown reranker {name!r}. "
            f"Available: {sorted(NAMED_RERANKERS)}"
        )

    catalog_entry = NAMED_RERANKERS[name]
    if not overrides:
        return catalog_entry

    base = catalog_entry.model_dump(mode="json")
    displaced = overlay_slots(base, preset=None, flags=overrides)
    return InProcessRerankerProfile.model_validate(displaced)


# =============================================================================
# Stage assembler
# =============================================================================


def resolve_retrieval_config(
    recipe_name: str,
    cache_key: str,
    reranker_name: Optional[str] = None,
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[RetrievalConfig, ProvenanceTree]:
    if recipe_name not in NAMED_RECIPES:
        raise UnknownRecipeError(
            f"Unknown recipe {recipe_name!r}. "
            f"Available: {sorted(NAMED_RECIPES)}"
        )

    catalog_retriever = NAMED_RECIPES[recipe_name]
    kind = catalog_retriever.params.kind
    overrides = overrides or {}

    # Pre-validate override paths before Pydantic.
    _validate_override_paths(overrides, recipe_name, kind)

    # Load preset, scoped to the ``retrieval`` sub-tree.
    preset_tree: Dict[str, Any] = {}
    if preset_name is not None:
        preset_tree = load_preset(preset_name).get("retrieval", {}) or {}

    # ---- Retriever (catalog-baseline) --------------------------------------
    catalog_retriever_dump = catalog_retriever.model_dump(mode="json")
    preset_retriever = preset_tree.get("retriever")
    flag_retriever = overrides.get("retriever")
    retriever_dump_resolved = overlay_slots(
        catalog_retriever_dump,
        preset=preset_retriever,
        flags=flag_retriever,
    )
    retriever_config = RetrieverConfig.model_validate(retriever_dump_resolved)

    # ---- Reranker ----------------------------------------------------------
    reranker_config, reranker_prov = _resolve_reranker_branch(
        reranker_name=reranker_name,
        overrides=overrides,
    )

    # ---- PerCardMetrics ----------------------------------------------------
    pcm_default = PerCardMetricsConfig().model_dump(mode="json")
    preset_pcm = preset_tree.get("per_card_metrics")
    flag_pcm = overrides.get("per_card_metrics")
    _validate_judge_profile_base(preset_pcm=preset_pcm, flag_pcm=flag_pcm)
    pcm_resolved = overlay_slots(pcm_default, preset=preset_pcm, flags=flag_pcm)
    pcm_config = PerCardMetricsConfig.model_validate(pcm_resolved)

    # ---- QueryProcessing --------------------------------------------------
    qp_default = QueryProcessingConfig().model_dump(mode="json")
    preset_qp = preset_tree.get("query_processing")
    flag_qp = overrides.get("query_processing")
    qp_resolved = overlay_slots(qp_default, preset=preset_qp, flags=flag_qp)
    qp_config = QueryProcessingConfig.model_validate(qp_resolved)

    # ---- Shared -----------------------------------------------------------
    shared_config = SharedRetrievalConfig(cache_key=cache_key)

    # ---- Compose ----------------------------------------------------------
    rc = RetrievalConfig(
        query_processing=qp_config,
        retriever=retriever_config,
        reranker=reranker_config,
        per_card_metrics=pcm_config,
        shared=shared_config,
    )

    # =====================================================================
    # Provenance
    # =====================================================================
    prov: ProvenanceTree = {}

    # Retriever -- catalog-baseline, preset/flag layered.
    prov.update(_trace_layered(
        shape=catalog_retriever_dump,
        preset_layer=preset_retriever,
        flag_layer=flag_retriever,
        path_prefix="retrieval.retriever",
        flag_prefix="retriever",
        baseline_source="catalog",
        baseline_detail=recipe_name,
        preset_name=preset_name,
    ))

    # Reranker -- branch-specific provenance produced above.
    prov.update(reranker_prov)

    # PerCardMetrics -- default-baseline.
    prov.update(_trace_layered(
        shape=pcm_default,
        preset_layer=preset_pcm,
        flag_layer=flag_pcm,
        path_prefix="retrieval.per_card_metrics",
        flag_prefix="per_card_metrics",
        baseline_source="default",
        baseline_detail=None,
        preset_name=preset_name,
    ))

    # QueryProcessing -- default-baseline.
    prov.update(_trace_layered(
        shape=qp_default,
        preset_layer=preset_qp,
        flag_layer=flag_qp,
        path_prefix="retrieval.query_processing",
        flag_prefix="query_processing",
        baseline_source="default",
        baseline_detail=None,
        preset_name=preset_name,
    ))

    # Shared.cache_key -- always flag-sourced (per-run identity).
    prov["retrieval.shared.cache_key"] = FieldProvenance(
        source="flag",
        detail=f"--cache-key {cache_key}",
    )

    return rc, prov


# =============================================================================
# Override-path pre-validation
# =============================================================================


def _validate_override_paths(
    overrides: Dict[str, Any], recipe_name: str, kind: str,
) -> None:
    unknown_top = set(overrides.keys()) - _RECOGNIZED_TOP_LEVEL
    if unknown_top:
        raise ValueError(
            f"Unknown override key {sorted(unknown_top)[0]!r}. "
            f"Recognized: retriever, reranker, per_card_metrics, query_processing."
        )

    # ---- retriever subtree ----
    retriever_o = overrides.get("retriever")
    if isinstance(retriever_o, dict):
        for key in retriever_o.keys():
            if key not in _VALID_RETRIEVER_KEYS:
                raise ValueError(
                    f"Unknown override key 'retriever.{key}'. "
                    f"Valid keys under 'retriever': {sorted(_VALID_RETRIEVER_KEYS)}."
                )
        params_o = retriever_o.get("params")
        if isinstance(params_o, dict):
            valid = _VALID_PARAMS_BY_KIND[kind]
            for key in params_o.keys():
                if key in _FORBIDDEN_INDEXED_LIST_KEYS:
                    raise ValueError(
                        f"Indexed override 'params.{key}[i].*' is not supported "
                        f"on {kind!r} recipe {recipe_name!r}. "
                        f"Reference a different catalog entry."
                    )
                if key not in valid:
                    raise ValueError(
                        f"Override path 'retriever.params.{key}' is not valid "
                        f"for kind {kind!r}. "
                        f"Valid for this kind: {sorted(valid)}."
                    )

    # ---- reranker subtree ----
    if "reranker" in overrides:
        r = overrides["reranker"]
        if r is not None and isinstance(r, dict):
            unknown_r = set(r.keys()) - _VALID_RERANKER_KEYS
            if unknown_r:
                raise ValueError(
                    f"Unknown override key 'reranker.{sorted(unknown_r)[0]}'. "
                    f"Valid keys under 'reranker': {sorted(_VALID_RERANKER_KEYS)}."
                )
            rp = r.get("reranker_profile")
            if isinstance(rp, dict):
                _check_field_names(
                    rp.keys(), InProcessRerankerProfile,
                    path_prefix="reranker.reranker_profile",
                )

    # ---- per_card_metrics subtree ----
    pcm = overrides.get("per_card_metrics")
    if isinstance(pcm, dict):
        _check_field_names(
            pcm.keys(), PerCardMetricsConfig,
            path_prefix="per_card_metrics",
        )
        jp = pcm.get("judge_profile")
        if isinstance(jp, dict):
            _check_field_names(
                jp.keys(), InProcessRerankerProfile,
                path_prefix="per_card_metrics.judge_profile",
            )

    # ---- query_processing subtree ----
    qp = overrides.get("query_processing")
    if isinstance(qp, dict):
        _check_field_names(
            qp.keys(), QueryProcessingConfig,
            path_prefix="query_processing",
        )


def _check_field_names(keys, model_cls, path_prefix: str) -> None:
    valid = set(model_cls.model_fields.keys())
    for key in keys:
        if key not in valid:
            raise ValueError(
                f"Override path '{path_prefix}.{key}' is not a field on "
                f"{model_cls.__name__}. Valid: {sorted(valid)}."
            )


def _validate_judge_profile_base(
    preset_pcm: Optional[Dict[str, Any]],
    flag_pcm: Optional[Dict[str, Any]],
) -> None:
    if not isinstance(flag_pcm, dict):
        return
    flag_jp = flag_pcm.get("judge_profile")
    if not isinstance(flag_jp, dict):
        return
    preset_jp = (preset_pcm or {}).get("judge_profile") if isinstance(preset_pcm, dict) else None
    if not isinstance(preset_jp, dict):
        raise ValueError(
            "per_card_metrics.judge_profile is None by default; field-level "
            "overrides require a complete base profile set via preset. "
            "Either set the full judge_profile in a preset or omit the override."
        )


# =============================================================================
# Reranker branch
# =============================================================================


def _resolve_reranker_branch(
    reranker_name: Optional[str],
    overrides: Dict[str, Any],
) -> Tuple[Optional[RerankerConfig], ProvenanceTree]:
    reranker_overrides_present = "reranker" in overrides
    user_reranker = overrides.get("reranker") if reranker_overrides_present else None

    # Branch 1: explicit disable.
    if reranker_overrides_present and user_reranker is None:
        return None, {
            "retrieval.reranker": FieldProvenance(
                source="flag", detail="--set reranker=null",
            )
        }

    # Branch 2: named reranker (with optional field-level overrides).
    if reranker_name is not None:
        rp_flag_overrides: Optional[Dict[str, Any]] = None
        if isinstance(user_reranker, dict):
            rp_flag_overrides = user_reranker.get("reranker_profile")
        profile = resolve_reranker_profile(reranker_name, overrides=rp_flag_overrides)
        config = RerankerConfig(reranker_profile=profile)

        catalog_rp = NAMED_RERANKERS[reranker_name].model_dump(mode="json")
        prov = _trace_layered(
            shape=catalog_rp,
            preset_layer=None,
            flag_layer=rp_flag_overrides,
            path_prefix="retrieval.reranker.reranker_profile",
            flag_prefix="reranker.reranker_profile",
            baseline_source="named_reranker",
            baseline_detail=reranker_name,
            preset_name=None,
        )
        return config, prov

    # Branch 3: flag-overrides without a base name.
    if reranker_overrides_present and user_reranker is not None:
        raise ValueError(
            "reranker field-level overrides require a base reranker; "
            "supply --reranker NAME or remove the override."
        )

    # Branch 4: absent.
    return None, {}


# =============================================================================
# Layered provenance walker
# =============================================================================


def _trace_layered(
    shape: Dict[str, Any],
    preset_layer: Optional[Dict[str, Any]],
    flag_layer: Optional[Dict[str, Any]],
    path_prefix: str,
    flag_prefix: str,
    baseline_source: Source,
    baseline_detail: Optional[str],
    preset_name: Optional[str],
) -> ProvenanceTree:
    out: ProvenanceTree = {}
    _trace_layered_recursive(
        shape, preset_layer, flag_layer,
        path_prefix, flag_prefix,
        baseline_source, baseline_detail, preset_name, out,
    )
    return out


def _trace_layered_recursive(
    shape: Dict[str, Any],
    preset: Optional[Dict[str, Any]],
    flags: Optional[Dict[str, Any]],
    path: str,
    flag_path: str,
    baseline_source: Source,
    baseline_detail: Optional[str],
    preset_name: Optional[str],
    out: ProvenanceTree,
) -> None:
    preset = preset or {}
    flags = flags or {}
    for key, value in shape.items():
        leaf = f"{path}.{key}" if path else key
        flag_leaf = f"{flag_path}.{key}" if flag_path else key
        if isinstance(value, dict):
            sub_preset = preset.get(key) if isinstance(preset.get(key), dict) else None
            sub_flags = flags.get(key) if isinstance(flags.get(key), dict) else None
            _trace_layered_recursive(
                value, sub_preset, sub_flags,
                leaf, flag_leaf,
                baseline_source, baseline_detail, preset_name, out,
            )
            continue
        if key in flags:
            out[leaf] = FieldProvenance(
                source="flag", detail=f"--set {flag_leaf}",
            )
        elif key in preset:
            out[leaf] = FieldProvenance(
                source="preset", detail=preset_name,
            )
        else:
            out[leaf] = FieldProvenance(
                source=baseline_source, detail=baseline_detail,
            )
