"""Graph-stage configuration assembler + leaf composers.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from rag_backend.core.models.inference.task_configs import ClusteringProfile, NERProfile
from rag_backend.core.models.inference.validators import validate_graph_embedding_profile
from rag_backend.core.models.run_config import GraphConfig
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import FieldProvenance, ProvenanceTree, trace_overlay
from rag_backend.resolution.slot_overlay import overlay_slots
from rag_backend.resolution.vector_config import resolve_profile


def resolve_extraction_config(
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> NERProfile:
    """Resolve the NER/extraction profile by slot displacement (P-2).
    """
    slot_row: Dict[str, Any] = NERProfile().model_dump(mode="json")

    preset_ner: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_ner = preset.get("ner")

    displaced = overlay_slots(slot_row, preset=preset_ner, flags=overrides)
    return NERProfile.model_validate(displaced)


def resolve_clustering_config(
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ClusteringProfile:
    """Resolve the clustering profile by slot displacement.
    """
    slot_row: Dict[str, Any] = ClusteringProfile().model_dump(mode="json")

    preset_clustering: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_clustering = preset.get("clustering")

    displaced = overlay_slots(slot_row, preset=preset_clustering, flags=overrides)
    return ClusteringProfile.model_validate(displaced)

_DEFAULT_GRAPH_PROFILE_NAME = "generic_dense"


def resolve_graph_config(
    embedding_profile_name: Optional[str] = None,
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[GraphConfig, ProvenanceTree]:
    """Assemble a ``GraphConfig`` from catalog + leaves + flag displacements.
    """
    overrides = overrides or {}
    graph_overrides = overrides.get("graph") or {}

    embedding_name = embedding_profile_name or _DEFAULT_GRAPH_PROFILE_NAME
    embedding_overrides = graph_overrides.get("embedding_profile")
    embedding_profile = resolve_profile(embedding_name, embedding_overrides)
    validate_graph_embedding_profile(embedding_profile)

    clustering_profile = resolve_clustering_config(
        preset_name=preset_name,
        overrides=graph_overrides.get("clustering"),
    )
    ner_profile = resolve_extraction_config(
        preset_name=preset_name,
        overrides=graph_overrides.get("ner"),
    )

    gc = GraphConfig(
        embedding_profile=embedding_profile,
        embedding_profile_name=embedding_name,
        clustering_profile=clustering_profile,
        ner_profile=ner_profile,
    )

    prov: ProvenanceTree = {}
    for field_name in embedding_profile.model_fields_set:
        path = f"graph.embedding_profile.{field_name}"
        if (embedding_overrides or {}).get(field_name) is not None:
            prov[path] = FieldProvenance(
                source="flag", detail=f"--set graph.embedding_profile.{field_name}"
            )
        else:
            prov[path] = FieldProvenance(source="catalog", detail=embedding_name)

    preset_clustering: Optional[Dict[str, Any]] = None
    preset_ner: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_clustering = preset.get("clustering")
        preset_ner = preset.get("ner")
    prov.update(
        trace_overlay(
            ClusteringProfile().model_dump(mode="json"),
            preset=preset_clustering,
            flags=graph_overrides.get("clustering"),
            path_prefix="graph.clustering",
            preset_name=preset_name,
        )
    )
    prov.update(
        trace_overlay(
            NERProfile().model_dump(mode="json"),
            preset=preset_ner,
            flags=graph_overrides.get("ner"),
            path_prefix="graph.ner",
            preset_name=preset_name,
        )
    )
    return gc, prov