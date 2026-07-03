"""Provenance carriers for the ``--explain`` surface.
"""
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict


Source = Literal["default", "preset", "flag", "catalog", "named_reranker"]
"""Where a field's final value originated.

- ``default``: the Pydantic field's resting default.
- ``preset``: a named preset's displacement tree.
- ``flag``: an explicit per-call override (e.g., ``--set``).
- ``catalog``: a curated catalog entry (vector profiles, retrieval recipes).
- ``named_reranker``: a curated reranker-catalog entry; distinguished
  from ``catalog`` so the CLI can render reranker-sourced fields
  with their own provenance note (different catalog, same shape).
"""


class FieldProvenance(BaseModel):
    """Source attribution for one resolved value."""

    model_config = ConfigDict(frozen=True)

    source: Source
    detail: Optional[str] = None


# Flat path -> FieldProvenance. Aliased for callsite clarity.
ProvenanceTree = Dict[str, FieldProvenance]


def trace_overlay(
    slot_row: Dict[str, Any],
    preset: Optional[Dict[str, Any]],
    flags: Optional[Dict[str, Any]],
    path_prefix: str,
    preset_name: Optional[str] = None,
) -> ProvenanceTree:
    """Record where each value in an overlaid slot row originated.
    """
    out: ProvenanceTree = {}
    _trace_recursive(slot_row, preset, flags, path_prefix, preset_name, out)
    return out


def _trace_recursive(
    slot_row: Dict[str, Any],
    preset: Optional[Dict[str, Any]],
    flags: Optional[Dict[str, Any]],
    path: str,
    preset_name: Optional[str],
    out: ProvenanceTree,
) -> None:
    preset = preset or {}
    flags = flags or {}
    for key, default_value in slot_row.items():
        leaf_path = f"{path}.{key}" if path else key
        in_preset = key in preset
        in_flags = key in flags
        if isinstance(default_value, dict):
            sub_preset = preset.get(key) if isinstance(preset.get(key), dict) else None
            sub_flags = flags.get(key) if isinstance(flags.get(key), dict) else None
            _trace_recursive(
                default_value, sub_preset, sub_flags, leaf_path, preset_name, out
            )
            continue
        if in_flags:
            out[leaf_path] = FieldProvenance(source="flag", detail=f"--set {leaf_path}")
        elif in_preset:
            out[leaf_path] = FieldProvenance(source="preset", detail=preset_name)
        else:
            out[leaf_path] = FieldProvenance(source="default")