"""WalkSpec leaf composer.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from rag_backend.core.rag.walks.types import WalkSpec
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.slot_overlay import overlay_slots


def resolve_walk_spec(
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> WalkSpec:
    slot_row: Dict[str, Any] = WalkSpec().model_dump(mode="json")

    preset_walk: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_walk = preset.get("walk")

    displaced = overlay_slots(
        slot_row,
        preset=preset_walk,
        flags=overrides,
    )
    return WalkSpec.model_validate(displaced)