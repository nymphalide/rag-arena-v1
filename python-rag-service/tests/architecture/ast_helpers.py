"""Shared AST primitives for architecture tests.

Common helpers used by `test_dbos_orchestration.py` (and the future
LAW-1.c / LAW-12.b updates to `test_invariants.py`). Kept narrow on
purpose: only the genuinely shared primitives live here. Test-file-
specific predicates (e.g. "is this a DBOS configured-instance class?")
stay with the test that uses them.

The public surface is what the helpers do, not who they help; names are
plain (no underscore prefix). File-private helpers in calling test
modules keep their `_` prefix per the existing convention.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable, List, Optional, Set

# Anchored on the repo root: this file is tests/architecture/<here>.
REPO_ROOT = Path(__file__).resolve().parents[2]


def parse(path: Path) -> ast.Module:
    """Read and parse a Python file into an AST."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def python_files(
    root: Path,
    skip_init: bool = True,
    skip_dirs: Iterable[str] = (),
) -> List[Path]:
    """Yield .py files under `root`, sorted.

    Skips `__pycache__` always, `__init__.py` by default, and any
    directory whose basename is in `skip_dirs` (matched anywhere in the
    path).
    """
    skip = set(skip_dirs)
    out: List[Path] = []
    for p in sorted(root.rglob("*.py")):
        parts = set(p.relative_to(root).parts)
        if "__pycache__" in parts:
            continue
        if parts & skip:
            continue
        if skip_init and p.name == "__init__.py":
            continue
        out.append(p)
    return out


def dotted_decorator(decorator: ast.expr) -> Optional[str]:
    """Return a decorator's target as a dotted name, or None if not extractable.

    Examples:
        @foo            -> "foo"
        @foo()          -> "foo"
        @foo.bar        -> "foo.bar"
        @foo.bar()      -> "foo.bar"
        @foo.bar.baz()  -> "foo.bar.baz"

    Subscripted or otherwise non-name decorator targets (rare) return None.
    """
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    parts: List[str] = []
    while isinstance(target, ast.Attribute):
        parts.append(target.attr)
        target = target.value
    if isinstance(target, ast.Name):
        parts.append(target.id)
        return ".".join(reversed(parts))
    return None


def decorator_targets(node: ast.AST) -> Set[str]:
    """Return the set of dotted decorator names applied to a function or class.

    Skips any decorator whose target isn't a plain name or attribute access
    (e.g. a subscripted expression).
    """
    out: Set[str] = set()
    for dec in getattr(node, "decorator_list", []):
        name = dotted_decorator(dec)
        if name is not None:
            out.add(name)
    return out


def annotation_names(annotation: Optional[ast.expr]) -> Set[str]:
    """Collect every Name and Attribute reference in a type annotation.

    Walks `Optional[X]`, `List[X]`, `Tuple[X, Y]`, `Callable[[X], Y]`,
    `core.ports.relational.UnitOfWorkPort`, and similar, returning
    every short name encountered (the `id` for Name nodes, the rightmost
    `attr` for Attribute nodes). Callers test membership against a
    forbidden-name set; benign noise like `Optional` / `List` simply
    doesn't match.
    """
    if annotation is None:
        return set()
    out: Set[str] = set()
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out