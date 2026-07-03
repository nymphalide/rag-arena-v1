"""Slot-overlay engine — applies slot displacements.
"""
from typing import Any, Dict, Optional


def overlay_slots(
    slot_row: Dict[str, Any],
    preset: Optional[Dict[str, Any]] = None,
    flags: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resolved = _deep_merge(slot_row, preset or {})
    resolved = _deep_merge(resolved, flags or {})
    return resolved


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in overlay.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result