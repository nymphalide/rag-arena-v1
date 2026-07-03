"""Lawunit-stage configuration assembler.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from rag_backend.core.models.run_config import LawunitConfig
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import ProvenanceTree, trace_overlay
from rag_backend.resolution.slot_overlay import overlay_slots


def resolve_lawunit_config(
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[LawunitConfig, ProvenanceTree]:
    slot_row: Dict[str, Any] = LawunitConfig().model_dump(mode="json")
    preset_lawunit: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_lawunit = preset.get("lawunit")
    stage_overrides = (overrides or {}).get("lawunit")
    displaced = overlay_slots(slot_row, preset=preset_lawunit, flags=stage_overrides)
    lc = LawunitConfig.model_validate(displaced)
    prov = trace_overlay(
        slot_row,
        preset=preset_lawunit,
        flags=stage_overrides,
        path_prefix="lawunit",
        preset_name=preset_name,
    )
    return lc, prov