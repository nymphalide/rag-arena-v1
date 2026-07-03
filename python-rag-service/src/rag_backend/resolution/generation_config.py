"""Generation-stage configuration assembler.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

from pydantic import BaseModel

from rag_backend.config.catalog.generators import (
    NAMED_GENERATORS,
    UnknownGeneratorError,
)
from rag_backend.core.models.inference.profiles import (
    GenerationStrategyConfig,
    InProcessGenerationProfile,
    NetworkGenerationProfile,
)
from rag_backend.core.rag.generation.types import GenerationConfig
from rag_backend.core.rag.walks.types import WalkEdge, WalkSpec
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import FieldProvenance, ProvenanceTree
from rag_backend.resolution.slot_overlay import overlay_slots


# =============================================================================
# Override-grammar whitelist
# =============================================================================

_RECOGNIZED_TOP_LEVEL = {"chunk_count", "context_spec", "profile"}

_VALID_CONTEXT_SPEC_KEYS = set(WalkSpec.model_fields.keys())
# {"strategy", "max_depth_per_edge", "max_units", "dedupe"}

_VALID_EDGE_KEYS = {e.value for e in WalkEdge}
# {"part_of_up", "part_of_down", "references"}

_FORBIDDEN_PROFILE_KEYS = {"type"}


# =============================================================================
# Stage assembler
# =============================================================================


def resolve_generation_config(
    source_run_card_workflow_id: str,
    generator_name: str,
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[GenerationConfig, ProvenanceTree]:
    if generator_name not in NAMED_GENERATORS:
        raise UnknownGeneratorError(
            f"Unknown generator {generator_name!r}. "
            f"Available: {sorted(NAMED_GENERATORS)}"
        )

    overrides = overrides or {}
    _validate_override_paths(overrides)

    # Preset, scoped to the ``generation`` sub-tree.
    preset_tree: Dict[str, Any] = {}
    if preset_name is not None:
        preset_tree = load_preset(preset_name).get("generation", {}) or {}

    # ---- 1. Profile -- catalog baseline + field overrides ------------------
    catalog_profile = NAMED_GENERATORS[generator_name]
    preset_profile = preset_tree.get("profile")
    flag_profile = overrides.get("profile")
    catalog_profile_dump = catalog_profile.model_dump(mode="json")
    profile_resolved_dump = overlay_slots(
        catalog_profile_dump,
        preset=preset_profile,
        flags=flag_profile,
    )
    profile = _validate_generation_profile(profile_resolved_dump)

    # ---- 2. chunk_count -- default + preset + flag --------------------------
    default_cfg = GenerationConfig.model_construct  # we only need defaults
    defaults_row = _defaults_row()
    preset_overridable = {
        k: v for k, v in preset_tree.items() if k in ("chunk_count", "context_spec")
    }
    flag_overridable = {
        k: v for k, v in overrides.items() if k in ("chunk_count", "context_spec")
    }
    overridable_resolved = overlay_slots(
        defaults_row,
        preset=preset_overridable,
        flags=flag_overridable,
    )

    # ---- 3. Compose + validate ---------------------------------------------
    cfg = GenerationConfig(
        source_run_card_workflow_id=source_run_card_workflow_id,
        profile=profile,
        profile_name=generator_name,
        chunk_count=overridable_resolved["chunk_count"],
        context_spec=WalkSpec.model_validate(overridable_resolved["context_spec"]),
    )

    # =====================================================================
    # Provenance
    # =====================================================================
    prov: ProvenanceTree = {}

    # source_run_card_workflow_id: always a positional argument.
    prov["generation.source_run_card_workflow_id"] = FieldProvenance(
        source="flag",
        detail=f"positional argument ({source_run_card_workflow_id})",
    )

    # profile_name: always catalog-sourced (the user-facing name pins
    # which catalog entry they chose).
    prov["generation.profile_name"] = FieldProvenance(
        source="catalog",
        detail=generator_name,
    )

    # profile.*: catalog baseline, preset/flag layered.
    prov.update(_trace_layered(
        shape=catalog_profile_dump,
        preset_layer=preset_profile,
        flag_layer=flag_profile,
        path_prefix="generation.profile",
        flag_prefix="profile",
        baseline_source="catalog",
        baseline_detail=generator_name,
        preset_name=preset_name,
    ))

    # chunk_count, context_spec.*: default baseline, preset/flag layered.
    prov.update(_trace_layered(
        shape=defaults_row,
        preset_layer=preset_overridable,
        flag_layer=flag_overridable,
        path_prefix="generation",
        flag_prefix="",
        baseline_source="default",
        baseline_detail=None,
        preset_name=preset_name,
    ))

    return cfg, prov


# =============================================================================
# Defaults-row construction
# =============================================================================


def _defaults_row() -> Dict[str, Any]:
    chunk_count_field = GenerationConfig.model_fields["chunk_count"]
    context_spec_field = GenerationConfig.model_fields["context_spec"]
    return {
        "chunk_count": chunk_count_field.default,
        "context_spec": context_spec_field.default_factory().model_dump(mode="json"),  # type: ignore[misc]
    }


# =============================================================================
# Profile validator -- routes a JSON dict to the right union member
# =============================================================================


def _validate_generation_profile(dump: Dict[str, Any]) -> GenerationStrategyConfig:
    type_ = dump.get("type")
    if type_ == "network_generation":
        return NetworkGenerationProfile.model_validate(dump)
    if type_ == "in_process_generation":
        return InProcessGenerationProfile.model_validate(dump)
    raise ValueError(
        f"profile.type={type_!r} is not a recognised generation profile "
        f"discriminator. Expected 'network_generation' or "
        f"'in_process_generation'."
    )


# =============================================================================
# Override-path pre-validation
# =============================================================================


def _validate_override_paths(overrides: Dict[str, Any]) -> None:
    unknown_top = set(overrides.keys()) - _RECOGNIZED_TOP_LEVEL
    if unknown_top:
        raise ValueError(
            f"Unknown override key {sorted(unknown_top)[0]!r}. "
            f"Recognized: {sorted(_RECOGNIZED_TOP_LEVEL)}."
        )

    # ---- context_spec subtree ----
    context_spec_o = overrides.get("context_spec")
    if isinstance(context_spec_o, dict):
        unknown_cs = set(context_spec_o.keys()) - _VALID_CONTEXT_SPEC_KEYS
        if unknown_cs:
            raise ValueError(
                f"Unknown override key 'context_spec.{sorted(unknown_cs)[0]}'. "
                f"Valid keys: {sorted(_VALID_CONTEXT_SPEC_KEYS)}."
            )
        mdpe = context_spec_o.get("max_depth_per_edge")
        if isinstance(mdpe, dict):
            unknown_edges = set(mdpe.keys()) - _VALID_EDGE_KEYS
            if unknown_edges:
                raise ValueError(
                    f"Unknown override key "
                    f"'context_spec.max_depth_per_edge.{sorted(unknown_edges)[0]}'. "
                    f"Valid edge keys: {sorted(_VALID_EDGE_KEYS)}."
                )

    # ---- profile subtree ----
    profile_o = overrides.get("profile")
    if isinstance(profile_o, dict):
        forbidden = set(profile_o.keys()) & _FORBIDDEN_PROFILE_KEYS
        if forbidden:
            raise ValueError(
                f"Override 'profile.{sorted(forbidden)[0]}' is forbidden: "
                f"changing the discriminator switches union members. "
                f"Use --generator to select a different catalog entry."
            )


# =============================================================================
# Provenance walker -- lifted from retrieval, kept private here
# =============================================================================


def _trace_layered(
    shape: Dict[str, Any],
    preset_layer: Optional[Dict[str, Any]],
    flag_layer: Optional[Dict[str, Any]],
    path_prefix: str,
    flag_prefix: str,
    baseline_source: str,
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
    baseline_source: str,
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
