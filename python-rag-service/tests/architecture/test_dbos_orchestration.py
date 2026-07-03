"""Architectural guard for DBOS orchestration discipline.

Companion to `test_invariants.py`, same enforcement style: AST-only, one
assertion per invariant, named for what it pins. Replaces the
Prefect-3 guard (`test_prefect_orchestration.py`); the
durable-execution invariants are now DBOS-specific.

The five rules and what each test pins (all under
`src/rag_backend/service_layer/orchestrators/`):

  DBOS-a  Adapters live on `self`, data rides the edge. No `@DBOS.step`
          or `@DBOS.workflow` function/method carries a parameter (other
          than `self`) whose annotation references a `Protocol` from
          `rag_backend.core.ports.*`. A Protocol-typed parameter is the
          exact shape that crashed Pydantic v2 + Prefect 3 and is also
          the wrong shape under DBOS recovery: live adapter objects
          cannot ride the call edge across a workflow replay.

  DBOS-b  Module-level steps are dep-free. A module-level `@DBOS.step`
          function (one defined directly in a module body, not on a
          configured-instance class) cannot take a parameter whose
          annotation is a concrete class from `providers/`,
          `persistence/`, or one of the dep-bearing `core.rag.ingestion`
          operations. Module-level steps take data only; anything that
          touches an adapter is an instance method on a step class.

  DBOS-c  Every class whose instance methods carry `@DBOS.workflow` or
          `@DBOS.step` decorators inherits from `DBOSConfiguredInstance`
          and is itself decorated `@DBOS.dbos_class`. Both are mandatory
          for DBOS to register the class with its global recovery
          registry; either missing means recovery silently mistargets.

  DBOS-d  The bundle is private to its workflows module. `_bundle` in a
          stage's `workflows.py` is read only by `@DBOS.workflow`-
          decorated functions in the same module (plus the
          `bind_bundle` setter for its idempotency check). No other
          module in the codebase imports `_bundle`.

  DBOS-e  Every `bind_bundle` function in a `workflows.py` raises on a
          second call: its body contains a `raise RuntimeError(...)`
          guarded by an `if _bundle is not None` test. Double-binding
          is the failure mode that would silently swap an active bundle
          out from under in-flight workflows.

SCOPE: `src/rag_backend/service_layer/orchestrators/` for DBOS-a/b/c/e;
DBOS-d additionally scans the rest of `src/` and `tests/` for any
foreign imports of `_bundle`.

The tests pass vacuously today (the new file shape — `workflows.py`,
`steps.py`, per-stage `bundle.py` — does not yet exist; the helpers
return empty lists). They start enforcing once the migration creates
the files. That is the intended fail-loud-on-regression / pass-while-
empty shape, paired with the path-existence assertions in the LAW-7.a
update to `test_invariants.py`.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable, List, Set, Tuple

from tests.architecture.ast_helpers import (
    REPO_ROOT,
    annotation_names,
    decorator_targets,
    dotted_decorator,
    parse,
    python_files,
)

SRC_APP = REPO_ROOT / "src" / "rag_backend"
SRC_CLI = REPO_ROOT / "src" / "rag_backend_cli"
TESTS_DIR = REPO_ROOT / "tests"
ORCHESTRATORS_DIR = SRC_APP / "service_layer" / "orchestrators"
CORE_PORTS_DIR = SRC_APP / "core" / "ports"
PROVIDERS_DIR = SRC_APP / "providers"
PERSISTENCE_DIR = SRC_APP / "persistence"
INGESTION_OPS_DIR = SRC_APP / "core" / "rag" / "ingestion"

# Decorator dotted names we look for. We accept both `DBOS.workflow` and
# `dbos.workflow` (the SDK is usually imported as `from dbos import DBOS`,
# but `from dbos import workflow` is also legal); `_is_dbos_decorator`
# does the membership check.
_DBOS_STEP_DECORATORS = frozenset({"DBOS.step", "dbos.DBOS.step"})
_DBOS_WORKFLOW_DECORATORS = frozenset({"DBOS.workflow", "dbos.DBOS.workflow"})
_DBOS_CLASS_DECORATORS = frozenset({"DBOS.dbos_class", "dbos.DBOS.dbos_class"})

# The base class workflow/step classes must inherit from.
_CONFIGURED_INSTANCE_BASE = "DBOSConfiguredInstance"

# Dep-bearing operations in core.rag.ingestion that may NOT appear as
# parameters of module-level steps. (The dep-free pure helpers like
# `manifest_validator`, `unit_parser`, `resume_policy` are fine because
# they don't carry constructor-bound state.)
_DEP_BEARING_INGESTION_OPS = frozenset({
    "EnricherService",
    "ConceptExtractor",
    "ConceptResolver",
    "ReferenceExtractor",
})


# ─────────────────────────────────────────────────────────────────────
# File discovery
# ─────────────────────────────────────────────────────────────────────

def _orchestrator_py_files() -> List[Path]:
    """Every .py file under orchestrators/, sorted, no __init__.py."""
    if not ORCHESTRATORS_DIR.is_dir():
        return []
    return python_files(ORCHESTRATORS_DIR)


def _workflows_files() -> List[Path]:
    """`workflows.py` under each stage subdirectory of orchestrators/."""
    if not ORCHESTRATORS_DIR.is_dir():
        return []
    return sorted(ORCHESTRATORS_DIR.glob("*/workflows.py"))


def _steps_files() -> List[Path]:
    """`steps.py` under each stage subdirectory of orchestrators/."""
    if not ORCHESTRATORS_DIR.is_dir():
        return []
    return sorted(ORCHESTRATORS_DIR.glob("*/steps.py"))


# ─────────────────────────────────────────────────────────────────────
# Decorator predicates
# ─────────────────────────────────────────────────────────────────────

def _is_in(targets: Set[str], allowed: Iterable[str]) -> bool:
    return any(t in targets for t in allowed)


def _has_step_decorator(func: ast.AST) -> bool:
    return _is_in(decorator_targets(func), _DBOS_STEP_DECORATORS)


def _has_workflow_decorator(func: ast.AST) -> bool:
    return _is_in(decorator_targets(func), _DBOS_WORKFLOW_DECORATORS)


def _has_dbos_class_decorator(cls: ast.ClassDef) -> bool:
    return _is_in(decorator_targets(cls), _DBOS_CLASS_DECORATORS)


def _is_classmethod_or_staticmethod(func: ast.AST) -> bool:
    targets = decorator_targets(func)
    return "classmethod" in targets or "staticmethod" in targets


# ─────────────────────────────────────────────────────────────────────
# Protocol-name collection (core.ports)
# ─────────────────────────────────────────────────────────────────────

def _protocol_names_in_ports() -> Set[str]:
    """Class names defined as `class X(Protocol):` under core/ports/.

    A Protocol is any class whose bases include a name `Protocol`
    (matches `class X(Protocol):` and `class X(Protocol, ...):`).
    Subscripted bases like `Protocol[T]` are also accepted via the
    Subscript->value->Name chain.
    """
    out: Set[str] = set()
    if not CORE_PORTS_DIR.is_dir():
        return out
    for path in python_files(CORE_PORTS_DIR):
        tree = parse(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for base in node.bases:
                target = base.value if isinstance(base, ast.Subscript) else base
                if isinstance(target, ast.Name) and target.id == "Protocol":
                    out.add(node.name)
                    break
                if isinstance(target, ast.Attribute) and target.attr == "Protocol":
                    out.add(node.name)
                    break
    return out


# ─────────────────────────────────────────────────────────────────────
# Class-name collection (providers + persistence + dep-bearing ops)
# ─────────────────────────────────────────────────────────────────────

def _toplevel_class_names_in(root: Path) -> Set[str]:
    """Class names defined at module top level under `root`, recursively."""
    out: Set[str] = set()
    if not root.is_dir():
        return out
    for path in python_files(root):
        tree = parse(path)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                out.add(node.name)
    return out


def _forbidden_module_level_step_param_types() -> Set[str]:
    """The class-name set a module-level `@DBOS.step` parameter may NOT reference.

    Composed of (a) every top-level class defined under `providers/`,
    (b) every top-level class defined under `persistence/`, and (c) the
    explicit dep-bearing operations from `core.rag.ingestion` listed in
    `_DEP_BEARING_INGESTION_OPS`.
    """
    return (
        _toplevel_class_names_in(PROVIDERS_DIR)
        | _toplevel_class_names_in(PERSISTENCE_DIR)
        | set(_DEP_BEARING_INGESTION_OPS)
    )


# ─────────────────────────────────────────────────────────────────────
# Walking helpers: collect (function, enclosing-class-or-None) pairs
# ─────────────────────────────────────────────────────────────────────

_FuncDef = (ast.FunctionDef, ast.AsyncFunctionDef)


def _iter_functions(
    tree: ast.Module,
) -> Iterable[Tuple[ast.AST, ast.ClassDef | None]]:
    """Yield (func_node, enclosing_class) for every function in `tree`.

    Module-level functions yield `(func, None)`. Methods (functions
    directly inside a ClassDef body) yield `(func, class_node)`. Nested
    functions inside other functions are ignored — DBOS decorators on
    nested functions would be a bug of a different kind, not relevant
    here.
    """
    for node in tree.body:
        if isinstance(node, _FuncDef):
            yield node, None
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, _FuncDef):
                    yield sub, node


def _real_params(func: ast.AST) -> List[ast.arg]:
    """Return every arg of `func` (positional + kw-only), skipping `self`/`cls`."""
    args = func.args  # type: ignore[attr-defined]
    out: List[ast.arg] = []
    for collection in (args.posonlyargs, args.args, args.kwonlyargs):
        for a in collection:
            if a.arg in ("self", "cls"):
                continue
            out.append(a)
    return out


def _relpath(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT))


# ─────────────────────────────────────────────────────────────────────
# DBOS-a — no Protocol-typed params on @DBOS.step / @DBOS.workflow
# ─────────────────────────────────────────────────────────────────────

def test_dbos_a_steps_and_workflows_carry_no_protocol_typed_params() -> None:
    """A `Protocol` from core.ports never appears as a step/workflow param.

    Workflow bodies and step bodies are re-executed under DBOS recovery
    from a different stack frame; live Protocol-typed adapters cannot
    survive that re-execution. They live on `self` (bound at the worker's
    composition root via `DBOSConfiguredInstance`); data rides the edge.
    """
    forbidden = _protocol_names_in_ports()
    offenders: List[str] = []
    for path in _orchestrator_py_files():
        tree = parse(path)
        for func, _enclosing in _iter_functions(tree):
            if not (_has_step_decorator(func) or _has_workflow_decorator(func)):
                continue
            for arg in _real_params(func):
                names = annotation_names(arg.annotation)
                bad = names & forbidden
                if bad:
                    offenders.append(
                        f"{_relpath(path)}:{func.lineno} "  # type: ignore[attr-defined]
                        f"-- `{func.name}` param `{arg.arg}` is typed "  # type: ignore[attr-defined]
                        f"as Protocol(s) {sorted(bad)}"
                    )
    assert not offenders, (
        "DBOS-a -- @DBOS.step / @DBOS.workflow signatures must not "
        "carry parameters typed as core.ports Protocols. Adapters live "
        "on `self` (configured-instance constructor injection); data "
        "rides the call edge:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# DBOS-b — module-level steps are dep-free
# ─────────────────────────────────────────────────────────────────────

def test_dbos_b_module_level_steps_are_dep_free() -> None:
    """Module-level `@DBOS.step` functions take data only.

    A step defined at module scope (not on a configured-instance class)
    cannot reach a constructor-bound adapter. Any parameter typed as a
    concrete class from `providers/`, `persistence/`, or a dep-bearing
    `core.rag.ingestion` operation indicates the step should be an
    instance method on a step class instead.
    """
    forbidden = _forbidden_module_level_step_param_types()
    offenders: List[str] = []
    for path in _orchestrator_py_files():
        tree = parse(path)
        for func, enclosing in _iter_functions(tree):
            if enclosing is not None:
                continue  # instance methods are allowed to carry adapter types
            if not _has_step_decorator(func):
                continue
            for arg in _real_params(func):
                names = annotation_names(arg.annotation)
                bad = names & forbidden
                if bad:
                    offenders.append(
                        f"{_relpath(path)}:{func.lineno} "  # type: ignore[attr-defined]
                        f"-- module-level step `{func.name}` param "  # type: ignore[attr-defined]
                        f"`{arg.arg}` is typed as {sorted(bad)}"
                    )
    assert not offenders, (
        "DBOS-b -- module-level @DBOS.step functions take data only. "
        "If a step touches an adapter, lift it onto the appropriate "
        "configured-instance step class:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# DBOS-c — workflow/step classes inherit from DBOSConfiguredInstance
#          and are decorated @DBOS.dbos_class
# ─────────────────────────────────────────────────────────────────────

def _bases_include(cls: ast.ClassDef, name: str) -> bool:
    for base in cls.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(target, ast.Name) and target.id == name:
            return True
        if isinstance(target, ast.Attribute) and target.attr == name:
            return True
    return False


def test_dbos_c_workflow_step_classes_inherit_configured_instance() -> None:
    """Every step/workflow-bearing class is `DBOSConfiguredInstance` + `@DBOS.dbos_class`.

    DBOS uses the configured-instance global registry (keyed by
    `config_name`) to re-target workflow recovery onto the right
    instance. A class that hosts instance-method workflows/steps but
    is missing the base or the decorator is invisible to that registry;
    recovery silently mistargets or fails.
    """
    offenders: List[str] = []
    for path in _orchestrator_py_files():
        tree = parse(path)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            # Does this class own at least one instance method decorated
            # with @DBOS.step or @DBOS.workflow?
            has_instance_dbos_method = any(
                isinstance(sub, _FuncDef)
                and not _is_classmethod_or_staticmethod(sub)
                and (_has_step_decorator(sub) or _has_workflow_decorator(sub))
                for sub in node.body
            )
            if not has_instance_dbos_method:
                continue
            problems: List[str] = []
            if not _bases_include(node, _CONFIGURED_INSTANCE_BASE):
                problems.append(f"missing `{_CONFIGURED_INSTANCE_BASE}` base")
            if not _has_dbos_class_decorator(node):
                problems.append("missing `@DBOS.dbos_class` decorator")
            if problems:
                offenders.append(
                    f"{_relpath(path)}:{node.lineno} "
                    f"-- class `{node.name}`: " + "; ".join(problems)
                )
    assert not offenders, (
        "DBOS-c -- any class hosting instance-method @DBOS.step / "
        "@DBOS.workflow methods must inherit from DBOSConfiguredInstance "
        "AND be decorated @DBOS.dbos_class:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# DBOS-d — `_bundle` is private to its workflows module
# ─────────────────────────────────────────────────────────────────────

def _enclosing_module_funcs(tree: ast.Module) -> List[ast.AST]:
    return [n for n in tree.body if isinstance(n, _FuncDef)]


def _find_enclosing_func(
    tree: ast.Module, target: ast.AST
) -> ast.AST | None:
    """Return the top-level function that contains `target`, or None."""
    for func in _enclosing_module_funcs(tree):
        for sub in ast.walk(func):
            if sub is target:
                return func
    return None


def test_dbos_d_workflow_modules_are_only_readers_of_their_bundle() -> None:
    """`_bundle` is read only by workflows in its own module; no foreign imports.

    Two checks. (1) Inside each stage's `workflows.py`, any Load-context
    reference to the name `_bundle` must sit inside a function that is
    either decorated `@DBOS.workflow` or named `bind_bundle` (the
    idempotency-guarded setter, allowed to read the slot for its own
    check). (2) Across `src/` and `tests/`, no module other than a
    stage's `workflows.py` may `from <...>.workflows import _bundle`.
    """
    offenders: List[str] = []

    # (1) within-module reads
    for path in _workflows_files():
        tree = parse(path)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Name)
                and node.id == "_bundle"
                and isinstance(node.ctx, ast.Load)
            ):
                continue
            func = _find_enclosing_func(tree, node)
            if func is None:
                offenders.append(
                    f"{_relpath(path)}:{node.lineno} "
                    f"-- module-level read of `_bundle` (must be inside a "
                    f"@DBOS.workflow function or `bind_bundle`)"
                )
                continue
            name = func.name  # type: ignore[attr-defined]
            if name == "bind_bundle":
                continue
            if _has_workflow_decorator(func):
                continue
            # LAW-15.d clause (c): `_`-prefixed private helpers in the
            # same workflows module may read the slot -- they implement
            # shared workflow-body logic (e.g. `_run_retrieve_pipeline`)
            # without forcing bundle serialization across a call edge.
            if name.startswith("_"):
                continue
            offenders.append(
                f"{_relpath(path)}:{node.lineno} "
                f"-- read of `_bundle` inside `{name}` (not "
                f"@DBOS.workflow and not `bind_bundle`)"
            )

    # (2) foreign imports
    workflows_files_set = {p.resolve() for p in _workflows_files()}
    scan_roots = [SRC_APP, SRC_CLI, TESTS_DIR]
    for root in scan_roots:
        if not root.is_dir():
            continue
        for path in python_files(root):
            if path.resolve() in workflows_files_set:
                continue
            tree = parse(path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.module is None:
                    continue
                if not node.module.endswith("workflows"):
                    continue
                for alias in node.names:
                    if alias.name == "_bundle":
                        offenders.append(
                            f"{_relpath(path)}:{node.lineno} "
                            f"-- imports `_bundle` from `{node.module}`"
                        )

    assert not offenders, (
        "DBOS-d -- the per-stage `_bundle` is private to its workflows "
        "module; only @DBOS.workflow functions (plus `bind_bundle`) may "
        "read it, and no other module may import it:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# DBOS-e — bind_bundle is idempotency-guarded
# ─────────────────────────────────────────────────────────────────────

def _is_bundle_is_not_none(test: ast.expr) -> bool:
    """True iff `test` is the comparison `_bundle is not None`."""
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "_bundle"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _raises_runtime_error(node: ast.AST) -> bool:
    """True iff `node` is (or contains) `raise RuntimeError(...)`."""
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Raise) or sub.exc is None:
            continue
        exc = sub.exc
        if isinstance(exc, ast.Call):
            exc = exc.func
        if isinstance(exc, ast.Name) and exc.id == "RuntimeError":
            return True
        if isinstance(exc, ast.Attribute) and exc.attr == "RuntimeError":
            return True
    return False


def test_dbos_e_bundle_setter_is_idempotency_guarded() -> None:
    """`bind_bundle` raises on a second call.

    Required body shape (AST): an `if _bundle is not None:` whose body
    contains a `raise RuntimeError(...)`. Double-binding would swap an
    active bundle out from under in-flight workflows; raising loudly is
    the only safe response.
    """
    offenders: List[str] = []
    for path in _workflows_files():
        tree = parse(path)
        bind_bundles = [
            n for n in tree.body
            if isinstance(n, _FuncDef) and n.name == "bind_bundle"
        ]
        if not bind_bundles:
            offenders.append(
                f"{_relpath(path)} -- no `bind_bundle` function found "
                f"(every stage's workflows.py must define one)"
            )
            continue
        for func in bind_bundles:
            guarded = False
            for node in ast.walk(func):
                if (
                    isinstance(node, ast.If)
                    and _is_bundle_is_not_none(node.test)
                    and _raises_runtime_error(node)
                ):
                    guarded = True
                    break
            if not guarded:
                offenders.append(
                    f"{_relpath(path)}:{func.lineno} "  # type: ignore[attr-defined]
                    f"-- `bind_bundle` lacks the `if _bundle is not None: "
                    f"raise RuntimeError(...)` idempotency guard"
                )
    assert not offenders, (
        "DBOS-e -- every stage's `bind_bundle` must refuse a second "
        "binding by raising RuntimeError when `_bundle is not None`:\n  "
        + "\n  ".join(offenders)
    )