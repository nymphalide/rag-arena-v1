"""Vector-stage configuration assembler.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rag_backend.config.catalog.profiles import NAMED_PROFILES, UnknownProfileError
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.validators import (
    validate_at_most_one_profile_per_output_kind,
    validate_profile,
)
from rag_backend.core.models.run_config import VectorConfig
from rag_backend.core.rag.walks.types import WalkSpec
from rag_backend.resolution.ingestion_config import resolve_quote_config
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import (
    FieldProvenance,
    ProvenanceTree,
    trace_overlay,
)
from rag_backend.resolution.slot_overlay import overlay_slots
from rag_backend.resolution.walk_config import resolve_walk_spec


def resolve_profile(
    name: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> VectorStrategyConfig:
    """Resolve a single catalog profile name to a validated typed bundle.
    """
    if name not in NAMED_PROFILES:
        raise UnknownProfileError(
            f"Unknown profile {name!r}. Available: {sorted(NAMED_PROFILES)}"
        )

    catalog_entry = NAMED_PROFILES[name]
    if not overrides:
        validate_profile(catalog_entry)
        return catalog_entry

    base_dict = catalog_entry.model_dump(mode="json")
    displaced = overlay_slots(base_dict, preset=None, flags=overrides)
    profile_cls = type(catalog_entry)
    profile = profile_cls.model_validate(displaced)
    validate_profile(profile)
    return profile


def resolve_profiles(
    names: List[str],
    overrides_per_profile: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[VectorStrategyConfig]:
    """Resolve a list of catalog profile names with optional per-profile overrides.
    """
    if not names:
        raise UnknownProfileError("No profiles requested.")
    overrides_per_profile = overrides_per_profile or {}
    profiles = [resolve_profile(n, overrides_per_profile.get(n)) for n in names]
    validate_at_most_one_profile_per_output_kind(profiles)
    return profiles


def resolve_vector_config(
    profile_names: List[str],
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    force: bool = False,
    regenerate_questions: bool = True,
    embed_content_arm: bool = True,
    embed_questions_arm: bool = True,
) -> Tuple[VectorConfig, ProvenanceTree]:
    overrides = overrides or {}

    profile_overrides = overrides.get("profiles") or {}
    profiles = resolve_profiles(profile_names, profile_overrides)

    quote_overrides = overrides.get("quote")
    quote_config = resolve_quote_config(preset_name=preset_name, overrides=quote_overrides)

    walk_spec: Optional[WalkSpec] = None
    walk_overrides = overrides.get("walk")
    preset_walk: Optional[Dict[str, Any]] = None
    if any(p.provider == "transformers" for p in profiles):
        walk_spec = resolve_walk_spec(
            preset_name=preset_name, overrides=walk_overrides,
        )
        if preset_name is not None:
            preset_walk = load_preset(preset_name).get("walk")

    stage_slot_row: Dict[str, Any] = {"batch_size": VectorConfig.model_fields["batch_size"].default}
    preset_vector: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_vector = preset.get("vector")
    stage_overrides = overrides.get("vector")
    displaced_stage = overlay_slots(
        stage_slot_row, preset=preset_vector, flags=stage_overrides
    )

    vc = VectorConfig(
        profiles=profiles,
        profile_names=profile_names,
        quote_config=quote_config,
        batch_size=displaced_stage["batch_size"],
        force=force,
        regenerate_questions=regenerate_questions,
        embed_content_arm=embed_content_arm,
        embed_questions_arm=embed_questions_arm,
        walk_spec=walk_spec,
    )

    prov: ProvenanceTree = {}
    prov.update(
        trace_overlay(
            stage_slot_row,
            preset=preset_vector,
            flags=stage_overrides,
            path_prefix="vector",
            preset_name=preset_name,
        )
    )
    if walk_spec is not None:
        prov.update(
            trace_overlay(
                WalkSpec().model_dump(mode="json"),
                preset=preset_walk,
                flags=walk_overrides,
                path_prefix="walk",
                preset_name=preset_name,
            )
        )
    for i, (name, profile) in enumerate(zip(profile_names, profiles)):
        for field_name in profile.model_fields_set:
            path = f"vector.profiles[{i}].{field_name}"
            if profile_overrides.get(name, {}).get(field_name) is not None:
                prov[path] = FieldProvenance(source="flag", detail=f"--set profiles.{name}.{field_name}")
            else:
                prov[path] = FieldProvenance(source="catalog", detail=name)
    prov["vector.force"] = FieldProvenance(source="flag" if force else "default")
    for arm_field, arm_value in (
        ("regenerate_questions", regenerate_questions),
        ("embed_content_arm", embed_content_arm),
        ("embed_questions_arm", embed_questions_arm),
    ):
        prov[f"vector.{arm_field}"] = FieldProvenance(
            source="default" if arm_value else "flag"
        )
    return vc, prov