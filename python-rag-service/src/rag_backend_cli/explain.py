"""Shared --explain rendering for the CLI driving adapter.
"""
from typing import Any, Optional

import typer
from pydantic import BaseModel

from rag_backend.resolution import FieldProvenance, ProvenanceTree


def _lookup_path(model: BaseModel, path: str) -> Any:
    cursor: Any = model.model_dump(mode="json")
    for segment in path.split("."):
        if "[" in segment:
            name, idx = segment.split("[", 1)
            cursor = cursor[name][int(idx.rstrip("]"))]
        else:
            cursor = cursor[segment]
    return cursor


def _render_provenance_value(value: Any) -> str:
    if isinstance(value, str) and len(value) > 80:
        return f"{value[:77]!r}..."
    return repr(value)


def _print_explain(
        model: BaseModel,
        prov: ProvenanceTree,
        scope: Optional[str] = None,
) -> None:
    paths = sorted(prov.keys())
    if scope:
        paths = [p for p in paths if p.startswith(f"{scope}.")]

    typer.secho("Resolved configuration:", fg=typer.colors.CYAN, bold=True)
    for path in paths:
        # Strip the scope prefix (e.g., "retrieval.") for the object lookup
        lookup_path = path
        if scope and path.startswith(f"{scope}."):
            lookup_path = path[len(scope) + 1:]

        try:
            value = _lookup_path(model, lookup_path)
        except (AttributeError, IndexError, KeyError, ValueError):
            value = "<unresolved>"

        fp: FieldProvenance = prov[path]
        source_label = fp.source
        if fp.detail:
            source_label = f"{fp.source}: {fp.detail}"
        typer.echo(
            f"  {path}: {_render_provenance_value(value)}  "
            f"[{source_label}]"
        )