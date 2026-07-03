"""QuOTE leaf composer.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from rag_backend.core.models.inference.task_configs import QuOTEConfig
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.slot_overlay import overlay_slots


def resolve_quote_config(
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> QuOTEConfig:
    slot_row: Dict[str, Any] = QuOTEConfig().model_dump(mode="json")

    preset_quote: Optional[Dict[str, Any]] = None
    if preset_name is not None:
        preset = load_preset(preset_name)
        preset_quote = preset.get("quote")

    displaced = overlay_slots(
        slot_row,
        preset=preset_quote,
        flags=overrides,
    )
    return QuOTEConfig.model_validate(displaced)