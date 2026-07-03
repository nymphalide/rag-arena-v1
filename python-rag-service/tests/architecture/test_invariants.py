"""Architectural invariant enforcement — the AST / shape / structural half.

Stream H. Authored fresh against INVARIANTS.md — **rewritten, not
patched**, when INVARIANTS.md changes (INVARIANTS.md §5).

Split of enforcement (INVARIANTS.md §5):
  - dependency-direction laws  -> `.importlinter` (import-linter)
  - LAW-2.a tier gradient      -> `.importlinter` (custom contract,
                                  `rag_tier_contract.py`)
  - everything else mechanical -> this file (AST / directory /
                                  structural / path-existence /
                                  fixed-fixture)
  - `[review]` rows            -> neither; reviewer rules.

Each test maps to exactly one law/binding and is named for it. One
assertion per invariant so a failure points unambiguously.

SCOPE EXCLUSIONS (documented, temporary):
  - `src/rag_backend_cli/`: excluded from LAW-5.a only (still carries O_core /
    get_container; rebuilt by the separate rag_backend_cli/ patch).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import pytest

# Anchored on the repo root: this file is tests/architecture/<here>.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_APP = REPO_ROOT / "src" / "rag_backend"
SRC_CLI = REPO_ROOT / "src" / "rag_backend_cli"


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _py_files(root: Path) -> Iterable[Path]:
    """Every .py file under `root`, skipping caches."""
    for p in sorted(root.rglob("*.py")):
        parts = set(p.relative_to(REPO_ROOT).parts)
        if "__pycache__" in parts:
            continue
        yield p


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _decorator_names(node: ast.AST) -> List[str]:
    """Flatten a decorator into a dotted/callable name (best effort)."""
    names: List[str] = []
    for dec in getattr(node, "decorator_list", []):
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            names.append(target.attr)
    return names


def _is_provide_default(default: ast.expr | None) -> bool:
    """True if a parameter default is a `Provide[...]` marker."""
    if not isinstance(default, ast.Subscript):
        return False
    base = default.value
    if isinstance(base, ast.Name):
        return base.id == "Provide"
    if isinstance(base, ast.Attribute):
        return base.attr == "Provide"
    return False


# ─────────────────────────────────────────────────────────────────────
# LAW-2.b — every core/rag operation has a marker; DTOs carry `none`
# (LAW-2.a — the import arrow — is the custom import-linter contract.)
# ─────────────────────────────────────────────────────────────────────

_MARKER_RE = re.compile(r"^#\s*rag-tier:\s*(inner|outer|none)\b")
_RAG_DIR = SRC_APP / "core" / "rag"


def _first_marker(path: Path) -> str | None:
    for line in path.read_text(encoding="utf-8").splitlines()[:5]:
        m = _MARKER_RE.match(line.strip())
        if m:
            return m.group(1)
    return None


def test_law_2b_every_rag_module_has_wellformed_tier_marker():
    """Every non-__init__ core/rag module carries exactly one
    well-formed `# rag-tier: inner|outer|none` marker."""
    offenders: List[str] = []
    for path in _py_files(_RAG_DIR):
        if path.name == "__init__.py":
            continue
        text = path.read_text(encoding="utf-8")
        markers = [
            ln for ln in text.splitlines()[:5]
            if _MARKER_RE.match(ln.strip())
        ]
        if len(markers) != 1:
            rel = path.relative_to(REPO_ROOT)
            offenders.append(f"{rel}: found {len(markers)} markers")
    assert not offenders, (
        "LAW-2.b — each core/rag operation/DTO module needs exactly "
        "one well-formed `# rag-tier:` marker:\n  "
        + "\n  ".join(offenders)
    )


def test_law_2b_dto_modules_carry_none_marker():
    """The two off-axis DTO modules carry `# rag-tier: none`."""
    dto = {"enrichment_dto.py", "graph_dto.py"}
    for path in _py_files(_RAG_DIR):
        if path.name in dto:
            tier = _first_marker(path)
            assert tier == "none", (
                f"LAW-2.b — DTO module {path.name} must carry "
                f"`# rag-tier: none`, found {tier!r}"
            )


def test_law_2b_marker_is_a_comment_never_a_constant():
    """The marker is a structured comment, never a module constant —
    nothing named `rag_tier` / `RAG_TIER` is assigned at module level."""
    offenders: List[str] = []
    for path in _py_files(_RAG_DIR):
        for node in _parse(path).body:
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.lower() == "rag_tier":
                    offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, (
        "LAW-2.b — the tier marker must stay an inert comment, never "
        "a module constant:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-4.c / 4.d / 4.e — core/ports/ shape; the port/protocol split
# ─────────────────────────────────────────────────────────────────────

_PORTS_DIR = SRC_APP / "core" / "ports"


def _classdefs(path: Path) -> List[ast.ClassDef]:
    return [n for n in _parse(path).body if isinstance(n, ast.ClassDef)]


def _base_names(cls: ast.ClassDef) -> List[str]:
    out: List[str] = []
    for b in cls.bases:
        if isinstance(b, ast.Name):
            out.append(b.id)
        elif isinstance(b, ast.Attribute):
            out.append(b.attr)
    return out


def test_law_4c_ports_modules_hold_only_port_protocols():
    """core/ports/ exists; every class in it is named `*Port`."""
    assert _PORTS_DIR.is_dir(), "LAW-4.c — core/ports/ must exist"
    offenders: List[str] = []
    for path in _py_files(_PORTS_DIR):
        if path.name == "__init__.py":
            continue
        for cls in _classdefs(path):
            if not cls.name.endswith("Port"):
                offenders.append(f"{path.name}::{cls.name}")
    assert not offenders, (
        "LAW-4.c — every class in core/ports/ must be a `*Port`:\n  "
        + "\n  ".join(offenders)
    )


def test_law_4c_no_ports_file_under_adapters():
    """No `ports.py` exists under persistence/ or providers/."""
    offenders: List[str] = []
    for layer in ("persistence", "providers"):
        for path in _py_files(SRC_APP / layer):
            if path.name == "ports.py":
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, (
        "LAW-4.c — driven-adapter ports live in core/ports/; no "
        "`ports.py` may exist under an adapter layer:\n  "
        + "\n  ".join(offenders)
    )


def test_law_4d_ports_are_protocols_never_abc():
    """Every core/ports/ class subclasses Protocol, never abc.ABC."""
    offenders: List[str] = []
    for path in _py_files(_PORTS_DIR):
        if path.name == "__init__.py":
            continue
        for cls in _classdefs(path):
            bases = _base_names(cls)
            if "ABC" in bases:
                offenders.append(f"{path.name}::{cls.name} (ABC)")
            if "Protocol" not in bases:
                offenders.append(
                    f"{path.name}::{cls.name} (no Protocol base)"
                )
    assert not offenders, (
        "LAW-4.d — a port is a typing.Protocol, never abc.ABC:\n  "
        + "\n  ".join(offenders)
    )


def test_law_4e_port_protocol_filename_distinction():
    """`*Port` classes live only in core/ports/; `*Protocol` classes
    live only in `*_protocol.py` files (LAW-4.e)."""
    offenders: List[str] = []
    for path in _py_files(SRC_APP):
        rel = path.relative_to(SRC_APP)
        in_ports = rel.parts[:2] == ("core", "ports")
        is_protocol_file = path.name.endswith("_protocol.py")
        for cls in _classdefs(path):
            if cls.name.endswith("Port") and not in_ports:
                offenders.append(
                    f"{rel}::{cls.name} — *Port outside core/ports/"
                )
            if cls.name.endswith("Protocol") and not is_protocol_file:
                # Exclude typing.Protocol itself appearing as a base.
                offenders.append(
                    f"{rel}::{cls.name} — *Protocol outside a "
                    f"*_protocol.py file"
                )
    assert not offenders, (
        "LAW-4.e — published boundary = `*Port` in core/ports/; "
        "internal shape = `*Protocol` in a `*_protocol.py` file:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-N / LAW-N+1 — inference seam discipline
# ─────────────────────────────────────────────────────────────────────
#
# LAW-N pins nominal port declaration on the inference facade. Other
# adapter layers (persistence/) will get a parallel LAW when their
# boundary is touched; this batch only addresses providers/.
#
# LAW-N+1 keeps the dispatcher domain-blind: routing logic doesn't
# import recipes.

# Subsystem internals of InferenceService. The facade composes
# in-process and network gateways; both subtrees are mechanism-side
# collaborators, never exposed under port types to core/. Layer-based
# (rather than a hand-curated name set) so new gateways or adapters
# added under providers/in_process/ or providers/network/ are exempted
# by location, not by remembering to extend a list.
_PROVIDERS_DIR = SRC_APP / "providers"
_INFERENCE_SUBSYSTEM_DIRS = (
    _PROVIDERS_DIR / "in_process",
    _PROVIDERS_DIR / "network",
)


def _is_inference_subsystem_internal(path: Path) -> bool:
    """True for files under providers/{in_process,network}/."""
    return any(path.is_relative_to(d) for d in _INFERENCE_SUBSYSTEM_DIRS)


def _port_symbol_names() -> set[str]:
    names: set[str] = set()
    for path in _py_files(_PORTS_DIR):
        if path.name == "__init__.py":
            continue
        for cls in _classdefs(path):
            names.add(cls.name)
    return names


def test_law_n_providers_adapters_declare_a_port():
    """Every concrete adapter under providers/ inherits from at least
    one symbol in core/ports/, unless it is a subsystem internal of
    InferenceService (anything under providers/in_process/ or
    providers/network/ -- mechanism-side collaborators the facade
    composes, never exposed under a port type to core/)."""
    port_names = _port_symbol_names()
    assert port_names, "core/ports/ produced no port symbols"

    offenders: List[str] = []
    for path in _py_files(_PROVIDERS_DIR):
        if path.name == "__init__.py":
            continue
        # Subsystem-internal layers are exempted wholesale.
        if _is_inference_subsystem_internal(path):
            continue
        for cls in _classdefs(path):
            # Helper / private / DTO classes are not adapters.
            if cls.name.startswith("_"):
                continue
            bases = set(_base_names(cls))
            if not bases & port_names:
                rel = path.relative_to(SRC_APP)
                offenders.append(f"{rel}::{cls.name}")
    assert not offenders, (
        "LAW-N — every adapter class in providers/ must inherit from "
        "at least one symbol in core/ports/:\n  "
        + "\n  ".join(offenders)
    )


def test_law_n_plus_1_inference_service_is_domain_blind():
    """providers/inference_service.py imports nothing from core/rag/.

    The dispatcher routes; recipe knowledge stays out of it.
    """
    target = _PROVIDERS_DIR / "inference_service.py"
    assert target.is_file(), "providers/inference_service.py missing"

    offenders: List[str] = []
    tree = _parse(target)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith("rag_backend.core.rag"):
                offenders.append(f"from {mod} import ...")
        elif isinstance(node, ast.Import):
            for n in node.names:
                if n.name.startswith("rag_backend.core.rag"):
                    offenders.append(f"import {n.name}")
    assert not offenders, (
        "LAW-N+1 — providers/inference_service.py must not import "
        "from core/rag/:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-5 — Dependencies are injected, never located
# ─────────────────────────────────────────────────────────────────────

def test_law_5a_no_get_container_outside_runtime_and_api():
    """`get_container` is confined to composition roots / lifecycle seams.

    Post-DBOS-migration, the legitimate readers of the seeded container
    are:
      - the FastAPI request-scoped dependency layer
        (`api/dependencies.py`), which reaches `get_container()` to
        resolve per-request session factories from inside FastAPI's
        DI machinery.

    The two process composition roots (`entrypoints/api.py`,
    `entrypoints/worker.py`) construct their Container subclass
    DIRECTLY and seed it with `init_runtime(container)` -- they do not
    read back via `get_container()`. The CLI composition root
    (`rag_backend_cli/composition.py`) does the same.

    No business-logic module (service_layer, persistence, providers,
    core) may locate the container -- it receives its dependencies
    handed inward.

    AST-based: docstring or comment mentions of `get_container` (e.g.
    in module docstrings explaining the pattern) do not count.
    """
    offenders: List[str] = []
    allowed = {
        "src/rag_backend/api/dependencies.py",
    }
    for path in list(_py_files(SRC_APP)) + list(_py_files(SRC_CLI)):
        rel = path.relative_to(REPO_ROOT)
        if "src/rag_backend/runtime" in rel.as_posix():
            continue
        if rel.as_posix() in allowed:
            continue
        tree = _parse(path)
        for node in ast.walk(tree):
            # Catches both `from X import get_container` (ImportFrom alias)
            # and `get_container(...)` / `get_container` (Name reference).
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "get_container":
                        offenders.append(str(rel))
                        break
            elif isinstance(node, ast.Name) and node.id == "get_container":
                offenders.append(str(rel))
                break
    offenders = sorted(set(offenders))
    assert not offenders, (
        "LAW-5.a — `get_container` is forbidden outside the composition "
        "roots / lifecycle seams:\n  " + "\n  ".join(offenders)
    )


def _prefect_injected_functions(
    path: Path,
) -> Iterable[Tuple[ast.AsyncFunctionDef | ast.FunctionDef, List[str]]]:
    """Yield (func, decorator_names) for every function in `path` that
    carries a Prefect `@task`/`@flow` decorator AND an injected param."""
    for node in ast.walk(_parse(path)):
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        decs = _decorator_names(node)
        if not ({"task", "flow"} & set(decs)):
            continue
        args = node.args
        has_injected = any(
            _is_provide_default(d) for d in args.defaults
        ) or any(_is_provide_default(d) for d in args.kw_defaults)
        if has_injected:
            yield node, decs


def test_law_5_no_inject_machinery_anywhere():
    """RETIREMENT INVARIANT (supersedes LAW-5.b/5.c/5.d/5.e).

    The worker rewrite removed `@inject`/`Provide` entirely: flows,
    tasks, and operations now receive dependencies as explicit
    parameters handed inward from a composition root, and the container
    no longer wires anything. The old LAW-5.b/c/d/e laws policed the
    *mechanics* of `@inject` (keyword-only markers, innermost decorator,
    no-inject-on-flow, string-identifier markers); with the machinery
    gone they guard nothing. This single, stronger invariant replaces
    them: there is NO `@inject` decorator and NO `Provide[...]` marker
    in the application or CLI source at all.

    (dependency-injector is still imported in runtime/container.py for
    provider lifecycle — Resource/Factory/Singleton — but never for
    wiring. This test allows the import while forbidding the markers.)
    """
    offenders: List[str] = []
    for path in list(_py_files(SRC_APP)) + list(_py_files(SRC_CLI)):
        tree = _parse(path)
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            # @inject decorator on any def
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if "inject" in _decorator_names(node):
                    offenders.append(f"{rel}::{node.name} — @inject decorator")
            # Provide[...] marker anywhere
            if isinstance(node, ast.Subscript):
                base = node.value
                base_name = (
                    base.id if isinstance(base, ast.Name)
                    else base.attr if isinstance(base, ast.Attribute)
                    else None
                )
                if base_name == "Provide":
                    offenders.append(f"{rel} — Provide[...] marker")
    assert not offenders, (
        "LAW-5 (retired form) — no `@inject`/`Provide` may remain; "
        "dependencies are handed inward from a composition root:\n  "
        + "\n  ".join(sorted(set(offenders)))
    )


def _padded_defaults(args: ast.arguments) -> List[ast.expr | None]:
    """Defaults aligned to positional args (None where absent).

    Retained as a generic AST helper; the LAW-5.b test that used it has
    been retired (see test_law_5_no_inject_machinery_anywhere).
    """
    pad = len(args.args) - len(args.defaults)
    return [None] * pad + list(args.defaults)


def _slice_is_string_marker(node: ast.expr) -> bool:
    """True if a Provide[...] slice is a plain string identifier,
    possibly wrapped in a modifier call or a tuple `("name", modifier)`.

    Retained as a generic AST helper; the LAW-5.e test that used it has
    been retired (see test_law_5_no_inject_machinery_anywhere).
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.Tuple) and node.elts:
        return _slice_is_string_marker(node.elts[0])
    if isinstance(node, ast.Subscript):
        return _slice_is_string_marker(node.slice)
    return False


# ─────────────────────────────────────────────────────────────────────
# LAW-7 — The composition root is the only wiring point
# ─────────────────────────────────────────────────────────────────────

_RUNTIME_DIR = SRC_APP / "runtime"


def test_law_7a_containers_live_in_runtime_and_instantiate_only_at_composition_roots():
    """DeclarativeContainer subclasses live in `runtime/`, and the only
    modules that INSTANTIATE one are the three composition roots.

    Post-DBOS-migration there are two container subclasses, by design:
      - `runtime/container.py: Container` -- base, used by the FastAPI
        process and the CLI (infrastructure + persistence + network).
      - `runtime/local_compute.py: LocalComputeContainer(Container)` --
        worker-only superset that adds weight-bearing compute.

    Composition roots (the only modules that may call
    `Container(...)` / `LocalComputeContainer(...)`):
      - `entrypoints/api.py`              -- FastAPI process
      - `entrypoints/worker.py`           -- DBOS worker process
      - `rag_backend_cli/composition.py`  -- CLI per-command lifecycle

    The split between the two container subclasses is what LAW-1.c
    statically enforces: the FastAPI image cannot import the
    in-process compute machinery, and the worker image is the only
    process that loads model weights.
    """
    # 1. Container subclasses live under runtime/ (one of two known).
    found_subclasses: List[Tuple[str, str]] = []
    for path in _py_files(SRC_APP):
        for cls in _classdefs(path):
            bases = _base_names(cls)
            if "DeclarativeContainer" in bases or "Container" in bases:
                # Only count subclasses of DeclarativeContainer (directly
                # or transitively); skip Container itself when seen as
                # base of LocalComputeContainer if Container also stands
                # alone -- the AST check picks both up by base name.
                if "DeclarativeContainer" in bases:
                    found_subclasses.append((str(path.relative_to(SRC_APP)), cls.name))
                elif "Container" in bases and cls.name != "Container":
                    found_subclasses.append((str(path.relative_to(SRC_APP)), cls.name))

    expected_subclasses = {
        ("runtime/container.py", "Container"),
        ("runtime/local_compute.py", "LocalComputeContainer"),
    }
    actual_subclasses = set(found_subclasses)
    assert actual_subclasses == expected_subclasses, (
        f"LAW-7.a — expected DeclarativeContainer subclasses "
        f"{sorted(expected_subclasses)}, found {sorted(actual_subclasses)}"
    )

    # 2. Only the three composition roots may instantiate them.
    allowed_callers = {
        "src/rag_backend/entrypoints/api.py",
        "src/rag_backend/entrypoints/worker.py",
        "src/rag_backend_cli/composition.py",
    }
    forbidden_callers: List[str] = []
    container_classes = {"Container", "LocalComputeContainer"}
    for path in list(_py_files(SRC_APP)) + list(_py_files(SRC_CLI)):
        rel = str(path.relative_to(REPO_ROOT))
        if rel in allowed_callers:
            continue
        # The container definitions themselves don't count as
        # instantiations of themselves.
        if rel in ("src/rag_backend/runtime/container.py",
                   "src/rag_backend/runtime/local_compute.py"):
            continue
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in container_classes:
                    forbidden_callers.append(
                        f"{rel}:{node.lineno} -- {node.func.id}()"
                    )
    assert not forbidden_callers, (
        "LAW-7.a — DeclarativeContainer subclasses may be instantiated "
        "only at the three composition roots "
        f"({sorted(allowed_callers)}); found:\n  "
        + "\n  ".join(forbidden_callers)
    )


def test_law_7c_container_does_not_wire():
    """RETIREMENT INVARIANT (supersedes the old LAW-7.c).

    The old LAW-7.c asserted that `runtime/container.py` configured
    wiring (`WiringConfiguration`/`.wire(...)`) with a closed target
    set. The worker rewrite removed `@inject`/`Provide` everywhere, so
    the container no longer wires anything — asserting wiring *exists*
    would now be backwards. This replacement asserts the new truth: the
    container is a pure composition root and configures NO wiring.

    dependency-injector itself is still imported (for Resource/Factory/
    Singleton provider lifecycle); only the wiring machinery is gone.
    """
    container = _RUNTIME_DIR / "container.py"
    text = container.read_text(encoding="utf-8")
    # Strip comments/docstring mentions: only count real call/attribute uses.
    tree = ast.parse(text)
    wiring_uses: List[str] = []
    for node in ast.walk(tree):
        # `.wire(` calls
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "wire":
                wiring_uses.append("`.wire(...)` call")
        # `WiringConfiguration(...)` construction or assignment
        if isinstance(node, ast.Name) and node.id == "WiringConfiguration":
            wiring_uses.append("WiringConfiguration reference")
        if isinstance(node, ast.Attribute) and node.attr == "WiringConfiguration":
            wiring_uses.append("containers.WiringConfiguration reference")
    assert not wiring_uses, (
        "LAW-7.c (retired form) — runtime/container.py must NOT wire; "
        "it is a pure composition root and dependencies are handed "
        "inward. Found:\n  " + "\n  ".join(sorted(set(wiring_uses)))
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-8 — Asymmetric persistence machinery
# ─────────────────────────────────────────────────────────────────────

def test_law_8a_one_unit_of_work_relational_only():
    """Exactly one unit_of_work.py exists, under persistence/relational/;
    no `*UnitOfWork` class under persistence/graph/ or /vector/, and no
    top-level persistence/unit_of_work.py."""
    persistence = SRC_APP / "persistence"
    uow_files = [
        p for p in _py_files(persistence) if p.name == "unit_of_work.py"
    ]
    rels = [str(p.relative_to(persistence)) for p in uow_files]
    assert rels == ["relational/unit_of_work.py"], (
        f"LAW-8.a — exactly one unit_of_work.py, under "
        f"persistence/relational/; found {rels}"
    )
    offenders: List[str] = []
    for sub in ("graph", "vector"):
        for path in _py_files(persistence / sub):
            for cls in _classdefs(path):
                if cls.name.endswith("UnitOfWork"):
                    offenders.append(f"{sub}/{path.name}::{cls.name}")
    assert not offenders, (
        "LAW-8.a — only the relational subsystem has a Unit of Work:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-9.a — the registry-death check
# ─────────────────────────────────────────────────────────────────────

_REGISTRY_DICT_RE = re.compile(r"_(PROFILES|REGISTRY|DEFAULTS)$")


def _module_level_dict_names(tree: ast.Module) -> set[str]:
    """Names of module-level assignments whose value is a dict literal
    and whose name matches the registry shape (`*_PROFILES`, etc.)."""
    names: set[str] = set()
    for node in tree.body:
        targets = (
            node.targets if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign)
            else []
        )
        value = getattr(node, "value", None)
        if not isinstance(value, ast.Dict):
            continue
        for t in targets:
            if isinstance(t, ast.Name) and _REGISTRY_DICT_RE.search(t.id):
                names.add(t.id)
    return names


def test_law_9a_no_resolve_star_registry_functions():
    """The registry anti-pattern is forbidden: a module-level
    `resolve_*` *function* (not a method) whose body subscripts a
    *module-local* `*_PROFILES` / `*_REGISTRY` / `*_DEFAULTS` dict — a
    name->single-instance-default mapping paired with a lookup, both
    declared in the same file.

    The shape that's actually forbidden::

        # smell: registry + free function colocated, function looks it up
        EMBEDDER_DEFAULTS = {"openai": ..., "anthropic": ...}
        def resolve_embedder(name): return EMBEDDER_DEFAULTS[name]

    Three things are NOT the anti-pattern and pass this check:

      1. A `resolve_*` *method* on a class (e.g. `ConceptResolver.
         resolve_concepts`) — methods aren't module-level.
      2. A module-level `resolve_*` function that subscripts an
         *imported* catalog (e.g. `resolution/vector_config.py::
         resolve_profile` reading `NAMED_PROFILES` imported from
         `config/catalog/profiles.py`). The catalog is kind-3 data
         owned elsewhere; consuming it is just lookup, not the
         registry-plus-dispatch-function smell.
      3. A module-level `resolve_*` function that does precedence
         folding without subscripting any registry-shaped dict (e.g.
         `resolve_arm_plan`, `resolve_run_config`).

    The key signal of the anti-pattern is *colocation*: registry and
    function in the same module, function looks up the registry. That
    colocation is what tempts maintainers to "just add another entry"
    instead of designing a real catalog or polymorphism.
    """
    offenders: List[str] = []
    for path in _py_files(SRC_APP):
        if path.relative_to(SRC_APP).parts[:2] == ("config", "catalog"):
            continue  # the catalog is kind-3 data, not a registry
        tree = _parse(path)
        local_registry_dicts = _module_level_dict_names(tree)
        if not local_registry_dicts:
            continue  # no local registry -> no anti-pattern possible
        for node in tree.body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if not node.name.startswith("resolve_"):
                continue
            does_local_lookup = any(
                isinstance(inner, ast.Subscript)
                and isinstance(inner.value, ast.Name)
                and inner.value.id in local_registry_dicts
                for inner in ast.walk(node)
            )
            if does_local_lookup:
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}: module-level "
                    f"`{node.name}` subscripts local registry "
                    f"{sorted(local_registry_dicts)}"
                )
    assert not offenders, (
        "LAW-9.a — the registry anti-pattern (a module-level "
        "`resolve_*` function paired with a module-local registry "
        "dict it subscripts) is forbidden:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-9.c — resolution/ loader vs engine SRP split
# ─────────────────────────────────────────────────────────────────────

def _identifier_tokens(path: Path) -> set[str]:
    """Every identifier (Name/Attribute/func-and-arg name) used in the
    module's *code* — docstrings and comments excluded by construction,
    since ast does not surface them as Names."""
    tokens: set[str] = set()
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.Name):
            tokens.add(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.add(node.attr)
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            tokens.add(node.name)
    return tokens


def test_law_9c_presets_loader_has_no_displacement_logic():
    """resolution/presets.py loads the YAML source and contains no
    slot-displacement / precedence logic. Checked against *code*
    identifiers only — the docstring legitimately names `slot_overlay.py`
    when describing the SRP split, and that prose is not a violation."""
    presets = SRC_APP / "resolution" / "presets.py"
    tokens = _identifier_tokens(presets)
    smells = {
        t for t in tokens
        if re.search(r"overlay|displace|precedence", t, re.IGNORECASE)
    }
    assert not smells, (
        f"LAW-9.c — resolution/presets.py is the loader; it must hold "
        f"no displacement logic (found code identifiers: {sorted(smells)})"
    )


def test_law_9c_slot_overlay_engine_has_no_yaml_parsing():
    """resolution/slot_overlay.py applies displacements and contains no
    YAML/file parsing (no `yaml`, no `open(`)."""
    overlay = SRC_APP / "resolution" / "slot_overlay.py"
    text = overlay.read_text(encoding="utf-8")
    assert "yaml" not in text.lower() and "open(" not in text, (
        "LAW-9.c — resolution/slot_overlay.py is the engine; it must "
        "hold no YAML/file parsing"
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-10 — The path/anchor rule
# ─────────────────────────────────────────────────────────────────────

def test_law_10a_no_path_composition_in_core():
    """No module under core/ imports pathlib or references a filesystem
    path literal. Path constants live only in config/paths.py."""
    offenders: List[str] = []
    for path in _py_files(SRC_APP / "core"):
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pathlib":
                        offenders.append(
                            f"{path.relative_to(REPO_ROOT)}: "
                            f"imports pathlib"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module == "pathlib":
                    offenders.append(
                        f"{path.relative_to(REPO_ROOT)}: "
                        f"imports from pathlib"
                    )
    assert not offenders, (
        "LAW-10.a — core/ composes no filesystem paths:\n  "
        + "\n  ".join(offenders)
    )


def test_law_10b_declared_paths_resolve_on_disk():
    """Every path constant declared in config/paths.py resolves.

    Requires the `.project-root` marker at the repo root (LAW-10's
    anchor). If the marker is absent the test fails — a missing anchor
    is itself a LAW-10 defect, not a reason to skip."""
    import importlib.util

    assert (REPO_ROOT / ".project-root").is_file(), (
        "LAW-10 — the `.project-root` anchor marker must exist at the "
        "repository root"
    )
    paths_py = SRC_APP / "config" / "paths.py"
    spec = importlib.util.spec_from_file_location(
        "config_paths_under_test", paths_py
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]

    missing: List[str] = []
    for name in dir(module):
        if name.startswith("_"):
            continue
        value = getattr(module, name)
        if isinstance(value, Path):
            if not value.exists():
                missing.append(f"{name} = {value}")
    assert not missing, (
        "LAW-10.b — every path constant in config/paths.py must "
        "resolve on disk:\n  " + "\n  ".join(missing)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-12.a — invoke.py is a pure pass-through
# ─────────────────────────────────────────────────────────────────────

def test_law_12a_invoke_wrappers_are_pure_passthroughs():
    """Every `async def` in any `service_layer/operations/**/invoke.py`
    has a body that is a single `return await <call>(...)` (or a bare
    `await` for `-> None`). Module-level helpers (non-async, leading
    underscore) are not wrappers and are out of scope.

    Scope: operation invoke.py files only. The orchestrator's invoke.py
    files (`service_layer/orchestrators/<stage>/invoke.py`) are NOT
    pure pass-throughs by design — they ARE the engine boundary, where
    typed Python is marshaled to JSON, `DBOSClient` is constructed,
    workflow names are looked up, `EnqueueOptions` is built, and the
    result handle is awaited. That multi-statement body fits the
    architectural role of "driving port to the durable engine".
    LAW-12.b pins the engine-coupling shape for those files; this
    rule pins the pass-through shape for the operation ones.
    """
    offenders: List[str] = []
    operations_root = SRC_APP / "service_layer" / "operations"
    for path in _py_files(operations_root):
        if path.name != "invoke.py":
            continue
        for node in ast.walk(_parse(path)):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            body = [
                s for s in node.body
                if not (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                )
            ]  # drop the docstring
            ok = len(body) == 1 and isinstance(
                body[0], (ast.Return, ast.Expr)
            )
            if ok and isinstance(body[0], ast.Return):
                ok = isinstance(body[0].value, ast.Await)
            elif ok and isinstance(body[0], ast.Expr):
                ok = isinstance(body[0].value, ast.Await)
            if not ok:
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}::{node.name}"
                )
    assert not offenders, (
        "LAW-12.a — an operation invoke.py wrapper is a single "
        "`return await <impl>(...)`; it does not compose, log, or "
        "resolve configuration:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-12.b — the core-RAG top-level axis (two axes, per INVARIANTS)
# ─────────────────────────────────────────────────────────────────────

_STAGES = {"ingestion", "retrieval", "generation"}


def _stage_consumers_of(entry_module: str) -> set:
    """Which stage packages import `core.rag.<entry_module>`?

    Consumption is detected by scanning every module of each stage
    package for an import whose dotted path contains the entry's
    module path under core/rag/.
    """
    needle = f"rag_backend.core.rag.{entry_module}"
    consumers = set()
    for stage in _STAGES:
        stage_dir = _RAG_DIR / stage
        for path in stage_dir.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == needle or node.module.startswith(
                        needle + "."
                    ):
                        consumers.add(stage)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == needle or alias.name.startswith(
                            needle + "."
                        ):
                            consumers.add(stage)
    return consumers


def test_law_12b_core_rag_top_level_entries_belong_to_one_of_two_axes():
    """LAW-12.b — every top-level entry under core/rag/ (file or
    package, excluding __init__.py) belongs to exactly one of two
    categories:

    1. the stage axis — its name is drawn from the fixed, closed
       vocabulary {ingestion, retrieval, generation};
    2. the cross-stage primitive axis — a coherent domain operation
       consumed by at least two of the three stages, verified by
       inspecting imports from each stage's package into the entry.
       An entry consumed by fewer than two stages is over-promoted
       and must be folded into its single consuming stage.
    """
    offenders = []
    for p in sorted(_RAG_DIR.iterdir()):
        if p.name in {"__pycache__", "__init__.py"}:
            continue
        if p.is_dir() and p.name in _STAGES:
            continue  # stage axis
        entry = p.stem if p.is_file() else p.name
        consumers = _stage_consumers_of(entry)
        if len(consumers) < 2:
            offenders.append(
                f"core/rag/{p.name} — cross-stage primitive consumed by "
                f"{sorted(consumers) or 'no stage'}; needs >= 2 stages"
            )
    assert not offenders, (
        "LAW-12.b — a top-level core/rag/ entry is either a stage "
        "{ingestion, retrieval, generation} or a cross-stage primitive "
        "independently consumed by at least two stages:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-13.a — cache-key integrity (frozen-digest fixture)
# ─────────────────────────────────────────────────────────────────────

# The frozen expected digest. If a hashed config model's serialization,
# default, or field ordering shifts, this test fails loudly — the
# failure is the signal to consciously decide whether a
# cache-invalidating change was intended (LAW-13.a).
#
# Seeded against the post-4b tree. Thereafter frozen: any drift in a
# hashed config model's serialization/default/ordering fails the test
# (LAW-13.a) -- the signal to consciously decide if it was intended.
_FROZEN_CACHE_KEY_DIGEST = "0c2f2cef671ffda4963d3234cb8975072ebca69386e63b40cdb7d368db6e0b46"


@pytest.mark.skipif(
    _FROZEN_CACHE_KEY_DIGEST == "<SEED-ON-FIRST-RUN>",
    reason="LAW-13.a digest not yet seeded — run once, paste the digest",
)
def test_law_13a_cache_key_digest_is_stable():
    """Construct a known QuOTEConfig + profile set with pinned field
    values, compute the cache key, assert it equals the frozen digest."""
    from rag_backend.core.models.cache_key import compute_cache_key
    from rag_backend.core.models.inference.task_configs import QuOTEConfig
    from rag_backend.config.catalog.profiles import NAMED_PROFILES

    quote = QuOTEConfig()  # all pinned field defaults
    profiles = [NAMED_PROFILES["generic_dense"]]
    version_hash = "fixed-corpus-version-hash-for-the-test"

    digest = compute_cache_key(
        quote_config=quote,
        profiles=profiles,
        version_hash=version_hash,
    )
    assert digest == _FROZEN_CACHE_KEY_DIGEST, (
        f"LAW-13.a — cache-key digest changed.\n"
        f"  expected: {_FROZEN_CACHE_KEY_DIGEST}\n"
        f"  actual:   {digest}\n"
        f"A hashed config model's serialization/default/ordering "
        f"shifted. If the change was intended, update the frozen "
        f"digest consciously; otherwise it silently invalidates every "
        f"prior cache key."
    )

# ─────────────────────────────────────────────────────────────────────
# LAW-12.b — DBOSClient is imported only by orchestrator invoke modules
# ─────────────────────────────────────────────────────────────────────

def test_law_12b_dbos_client_imported_only_by_orchestrator_invoke_modules():
    """`DBOSClient` is the external-entry API for the engine: it's how a
    non-worker process (CLI, reconcile, HTTP route) enqueues a workflow
    onto the worker. Importing it anywhere else would mean a module
    other than the engine boundary is talking durable-execution-vendor
    semantics — exactly the coupling the orchestrator's driving port is
    designed to hide.

    The legal callers are the per-stage `invoke.py` modules under
    `service_layer/orchestrators/<stage>/`. Every other module reaches
    the worker through their `submit_*` functions.

    This is the AST companion to LAW-1.b's `forbidden -> dbos` edge:
    that contract keeps `dbos` out of `core/`, this one pins the
    DBOSClient symbol specifically to the orchestrator's engine seam.
    import-linter cannot make this distinction (it operates on module
    paths, not imported symbols), so the rule lives here.
    """
    orchestrators_root = (
        SRC_APP / "service_layer" / "orchestrators"
    )
    allowed_invoke_files = {
        p.resolve()
        for p in orchestrators_root.glob("*/invoke.py")
    }

    offenders: List[str] = []
    for path in list(_py_files(SRC_APP)) + list(_py_files(SRC_CLI)):
        if path.resolve() in allowed_invoke_files:
            continue
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "dbos":
                for alias in node.names:
                    if alias.name == "DBOSClient":
                        offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                        )
    assert not offenders, (
        "LAW-12.b — `DBOSClient` is imported only by orchestrator "
        "invoke modules (service_layer/orchestrators/<stage>/invoke.py); "
        "found imports in:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-12.c — Producer/consumer string contract stays in sync
# ─────────────────────────────────────────────────────────────────────

def test_law_12c_queue_and_workflow_names_match_across_producer_and_consumer():
    """The DBOS queue boundary is by string name. The producer
    (`service_layer/orchestrators/ingestion/invoke.py`) and the
    consumer (`entrypoints/worker.py` for the queue,
    `service_layer/orchestrators/ingestion/workflows.py` for the
    workflows) live in different processes and never share Python
    objects. They only meet in the DBOS system database, where the
    strings packed into `EnqueueOptions` must match what the worker
    has registered.

    This test pins the equality:
      * `_QUEUE_NAME` in invoke.py == `_QUEUE_NAME` in worker.py
      * Each `_WF_*` constant in invoke.py == `__name__` of a
        @DBOS.workflow function in workflows.py
      * The set of `_WF_*` values covers every @DBOS.workflow
        function (no workflow exists that invoke.py cannot address;
        no constant exists that has no workflow behind it)

    Pure AST inspection — no imports — so the test works without a
    live DBOS engine. The trade-off: workflow names are matched by
    function-def name, which means renaming a workflow without
    updating invoke.py is the failure mode this catches.
    """
    invoke_path = (
        SRC_APP / "service_layer" / "orchestrators" / "ingestion" / "invoke.py"
    )
    worker_path = SRC_APP / "entrypoints" / "worker.py"
    workflows_path = (
        SRC_APP / "service_layer" / "orchestrators" / "ingestion" / "workflows.py"
    )

    def _module_level_str_assignments(path: Path) -> dict:
        """Return {name: value} for top-level `NAME = "literal"` assigns."""
        tree = _parse(path)
        out: dict = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                out[target.id] = value.value
        return out

    invoke_strs = _module_level_str_assignments(invoke_path)
    worker_strs = _module_level_str_assignments(worker_path)

    # Queue name agreement between producer and consumer.
    assert "_QUEUE_NAME" in invoke_strs, (
        "LAW-12.c — invoke.py must define `_QUEUE_NAME` as a top-level "
        "string constant (the producer half of the queue contract)."
    )
    assert "_QUEUE_NAME" in worker_strs, (
        "LAW-12.c — worker.py must define `_QUEUE_NAME` as a top-level "
        "string constant (the consumer half of the queue contract)."
    )
    assert invoke_strs["_QUEUE_NAME"] == worker_strs["_QUEUE_NAME"], (
        f"LAW-12.c — queue name drift: invoke.py has "
        f"{invoke_strs['_QUEUE_NAME']!r}, worker.py has "
        f"{worker_strs['_QUEUE_NAME']!r}. The producer would enqueue "
        f"onto a queue the consumer is not listening on."
    )

    # Workflow names: every @DBOS.workflow function in workflows.py
    # must be addressable by exactly one `_WF_*` constant in invoke.py.
    workflows_tree = _parse(workflows_path)
    workflow_func_names = set()
    for node in workflows_tree.body:
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        for deco in node.decorator_list:
            # @DBOS.workflow()  -- Call whose func is Attribute(DBOS, workflow)
            if isinstance(deco, ast.Call):
                deco_func = deco.func
            else:
                deco_func = deco
            if (
                isinstance(deco_func, ast.Attribute)
                and isinstance(deco_func.value, ast.Name)
                and deco_func.value.id == "DBOS"
                and deco_func.attr == "workflow"
            ):
                workflow_func_names.add(node.name)
                break

    invoke_wf_constants = {
        name: value
        for name, value in invoke_strs.items()
        if name.startswith("_WF_")
    }
    invoke_wf_values = set(invoke_wf_constants.values())

    missing_constants = workflow_func_names - invoke_wf_values
    orphan_constants = invoke_wf_values - workflow_func_names

    assert not missing_constants and not orphan_constants, (
        "LAW-12.c — workflow name drift between invoke.py and "
        "workflows.py.\n"
        f"  Workflows defined in workflows.py: {sorted(workflow_func_names)}\n"
        f"  Constants in invoke.py:           {sorted(invoke_wf_values)}\n"
        f"  Workflows with no constant:       {sorted(missing_constants)}\n"
        f"  Constants with no workflow:       {sorted(orphan_constants)}"
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-12.d — invoke.py does not import workflows.py or steps.py
# ─────────────────────────────────────────────────────────────────────

def test_law_12d_invoke_does_not_import_workflows_or_steps():
    """The orchestrator's `invoke.py` is the public façade of the
    orchestrators package: external code (CLI, FastAPI, scripts)
    reaches the worker through it. The whole point of the
    producer/consumer split DBOS is built around is that the
    producer doesn't load the consumer's code.

    Concretely: importing a workflow function object just to read its
    `__name__` forces `workflows.py` to load, which forces `steps.py`
    to load, which drags every adapter Protocol, every Pydantic DTO,
    and (transitively, today) sklearn onto every caller of the
    façade. The codebase has chosen string-name addressing for
    workflows (see LAW-12.c) precisely to break that chain.

    This test pins the chain stays broken: no `invoke.py` in any
    orchestrator stage may import from a sibling `workflows.py` or
    `steps.py`. If a future maintainer adds such an import (perhaps
    "just to type-hint a parameter" or "just for one constant"), CI
    fails before the façade leaks.
    """
    orchestrators_root = SRC_APP / "service_layer" / "orchestrators"
    invoke_paths = sorted(orchestrators_root.glob("*/invoke.py"))
    assert invoke_paths, (
        "LAW-12.d — expected at least one orchestrator invoke.py to exist"
    )

    forbidden_module_suffixes = ("workflows", "steps")

    offenders: List[str] = []
    for invoke_path in invoke_paths:
        stage_pkg = (
            "rag_backend.service_layer.orchestrators."
            f"{invoke_path.parent.name}"
        )
        tree = _parse(invoke_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                # Catch both absolute (`...ingestion.workflows`) and
                # any same-package relative form that resolves there.
                last_segment = node.module.rsplit(".", 1)[-1]
                if (
                    last_segment in forbidden_module_suffixes
                    and node.module.startswith(stage_pkg)
                ):
                    offenders.append(
                        f"{invoke_path.relative_to(REPO_ROOT)}:"
                        f"{node.lineno} -> {node.module}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    last_segment = alias.name.rsplit(".", 1)[-1]
                    if (
                        last_segment in forbidden_module_suffixes
                        and alias.name.startswith(stage_pkg)
                    ):
                        offenders.append(
                            f"{invoke_path.relative_to(REPO_ROOT)}:"
                            f"{node.lineno} -> {alias.name}"
                        )

    assert not offenders, (
        "LAW-12.d — an orchestrator invoke.py imports from its sibling "
        "workflows.py or steps.py. The façade must address workflows "
        "by string name only (LAW-12.c); these imports drag the entire "
        "worker-side graph into every caller. Offenders:\n  "
        + "\n  ".join(offenders)
    )

# ─────────────────────────────────────────────────────────────────────
# LAW-3.4a / 3.4b -- VRAM lifecycle layering (mechanism vs coordinator)
# ─────────────────────────────────────────────────────────────────────
#
# Two LAWs, one per layer:
#
#   3.4a (mechanism): TensorEngine internals -- `loaded_keys` and
#       `evict_model` -- are not called from outside
#       providers/in_process/. The dispatcher is the only sanctioned
#       cross-package consumer, and even it reads them via the
#       InProcessGateway's exposed `tensor_engine` property.
#
#   3.4b (coordinator): `release_models_not_in` is defined on the
#       dispatcher (InferenceService), not on a gateway. The
#       coordinator role belongs to the facade; gateways are
#       mechanism-side collaborators.

_MECHANISM_NAMES = {"loaded_keys", "evict_model"}


def _calls_attribute(tree: ast.AST, name: str) -> bool:
    """True if any ``.<name>`` attribute access appears in ``tree``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
    return False


def test_law_3_4a_mechanism_names_only_called_from_providers_in_process():
    """``loaded_keys`` and ``evict_model`` are TensorEngine internals.

    Only callers in ``providers/in_process/`` may name them. The
    dispatcher reaches them via the InProcessGateway's
    ``tensor_engine`` property; outside ``providers/``, no module
    should access these attribute names at all.
    """
    offenders: List[str] = []
    in_process_root = _PROVIDERS_DIR / "in_process"
    for path in _py_files(SRC_APP):
        # Mechanism callers are sanctioned only inside in_process/.
        if path.is_relative_to(in_process_root):
            continue
        # The dispatcher is the one sanctioned cross-package caller of
        # both names. It accesses them via the InProcessGateway's
        # `tensor_engine` property -- explicit, single point of contact.
        if path == _PROVIDERS_DIR / "inference_service.py":
            continue
        tree = _parse(path)
        for name in _MECHANISM_NAMES:
            if _calls_attribute(tree, name):
                offenders.append(
                    f"{path.relative_to(SRC_APP)} -- references .{name}"
                )
    assert not offenders, (
        "LAW-3.4a -- TensorEngine mechanism names (loaded_keys, "
        "evict_model) are private to providers/in_process/; only the "
        "dispatcher may call them (via the gateway's tensor_engine "
        "property):\n  " + "\n  ".join(offenders)
    )


def test_law_3_4b_coordinator_defined_only_on_dispatcher():
    """``release_models_not_in`` is defined on InferenceService, nowhere else.

    AST walk over ``providers/``: any class outside
    ``inference_service.py`` that defines this method name is an
    illegal coordinator-role implementation.
    """
    coordinator_name = "release_models_not_in"
    dispatcher_path = _PROVIDERS_DIR / "inference_service.py"
    offenders: List[str] = []
    for path in _py_files(_PROVIDERS_DIR):
        if path == dispatcher_path:
            continue
        tree = _parse(path)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == coordinator_name
            ):
                offenders.append(f"{path.relative_to(SRC_APP)}::{node.name}")
    assert not offenders, (
        "LAW-3.4b -- the eviction coordinator (release_models_not_in) "
        "belongs to the dispatcher; gateways are mechanism-side "
        "collaborators:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-12.e -- DBOS step-class registration shape
# ─────────────────────────────────────────────────────────────────────
#
# Any class that hosts @DBOS.step-decorated methods MUST follow the
# canonical configured-instance shape:
#
#   @DBOS.dbos_class()
#   class FooSteps(DBOSConfiguredInstance):
#       def __init__(self, ...):
#           super().__init__("some.config.name")
#           ...
#
# Using `@DBOSConfiguredInstance("name")` as a decorator on a class
# that does NOT subclass DBOSConfiguredInstance short-circuits the
# instance registration the engine relies on for launch -- the
# dbos.workflow_status table never gets migrated, and the first attempt
# to enqueue a workflow crashes with UndefinedTable at submit time.
# The runtime symptom is opaque ("relation dbos.workflow_status does
# not exist"); the static shape is checkable.


def _has_dbos_step_method(cls: ast.ClassDef) -> bool:
    """True if any method on ``cls`` carries an @DBOS.step decorator."""
    for body_node in cls.body:
        if not isinstance(body_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for deco in body_node.decorator_list:
            target = deco.func if isinstance(deco, ast.Call) else deco
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "DBOS"
                and target.attr == "step"
            ):
                return True
    return False


def _has_dbos_class_decorator(cls: ast.ClassDef) -> bool:
    """True if the class is decorated with @DBOS.dbos_class()."""
    for deco in cls.decorator_list:
        target = deco.func if isinstance(deco, ast.Call) else deco
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "DBOS"
            and target.attr == "dbos_class"
        ):
            return True
    return False


def test_law_12e_dbos_step_classes_have_canonical_registration_shape():
    """Every class hosting an @DBOS.step method must subclass
    DBOSConfiguredInstance and be decorated with @DBOS.dbos_class()."""
    offenders: List[str] = []
    for path in _py_files(SRC_APP):
        tree = _parse(path)
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            if not _has_dbos_step_method(cls):
                continue
            bases = set(_base_names(cls))
            problems: List[str] = []
            if "DBOSConfiguredInstance" not in bases:
                problems.append("does not subclass DBOSConfiguredInstance")
            if not _has_dbos_class_decorator(cls):
                problems.append("is not decorated with @DBOS.dbos_class()")
            if problems:
                rel = path.relative_to(REPO_ROOT)
                offenders.append(
                    f"{rel}::{cls.name} -- " + "; ".join(problems)
                )
    assert not offenders, (
        "LAW-12.e -- a class with @DBOS.step methods is missing the "
        "canonical configured-instance shape. The combination of "
        "subclassing DBOSConfiguredInstance and decorating with "
        "@DBOS.dbos_class() is what registers the instance with the "
        "engine so launch-time schema migration runs; getting it wrong "
        "surfaces at first enqueue as `relation dbos.workflow_status "
        "does not exist`. Offenders:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-14.a -- every ORM relationship declares its loading strategy
# ─────────────────────────────────────────────────────────────────────
#
# SQLAlchemy's default for `relationship()` is `lazy="select"`, which
# emits a SELECT at attribute access time. Under async SQLAlchemy that
# emit fires synchronously and trips `MissingGreenlet` -- an opaque
# runtime crash whose cause is a single attribute access nowhere near
# the failure site. The defensive setting blessed by SQLAlchemy
# maintainers (Mike Bayer, Miguel Grinberg, the asyncio docs) is
# `lazy="raise"`: any unwanted lazy-load is a loud, explicit
# `InvalidRequestError` at the access site, not a silent SQL emit.
#
# This law requires every `relationship(...)` in
# `persistence/relational/models.py` to declare its loading strategy
# explicitly. The acceptable values are the documented set:
#   - "raise" / "raise_on_sql"  : default; forbids implicit IO
#   - "selectin" / "joined"     : eager loading where deliberately wanted
#   - "noload" / "write_only" / "dynamic"  : specialty strategies
# The default `lazy="select"` is forbidden because it's the unsafe one
# under async, and silence about it is what bit the codebase originally.


_ALLOWED_LAZY = {
    "raise",
    "raise_on_sql",
    "selectin",
    "joined",
    "subquery",
    "immediate",
    "noload",
    "write_only",
    "dynamic",
}

_MODELS_PATH = SRC_APP / "persistence" / "relational" / "models.py"


def _relationship_calls(tree: ast.Module):
    """Yield every `relationship(...)` Call node in the module."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # match both `relationship(...)` and `sa.orm.relationship(...)`
        if isinstance(func, ast.Name) and func.id == "relationship":
            yield node
        elif isinstance(func, ast.Attribute) and func.attr == "relationship":
            yield node


def test_law_14a_every_relationship_declares_loading_strategy():
    """Every `relationship(...)` in models.py must have `lazy=` set to
    one of the explicit strategies. Default (`lazy="select"`) is
    forbidden under async."""
    assert _MODELS_PATH.is_file(), f"expected {_MODELS_PATH} to exist"
    tree = _parse(_MODELS_PATH)

    offenders: List[str] = []
    for call in _relationship_calls(tree):
        lazy_value = None
        for kw in call.keywords:
            if kw.arg == "lazy" and isinstance(kw.value, ast.Constant):
                lazy_value = kw.value.value
                break
        if lazy_value is None:
            offenders.append(
                f"line {call.lineno}: relationship(...) without explicit lazy="
            )
        elif lazy_value not in _ALLOWED_LAZY:
            offenders.append(
                f"line {call.lineno}: lazy={lazy_value!r} "
                f"(allowed: {sorted(_ALLOWED_LAZY)})"
            )
    assert not offenders, (
        "LAW-14.a -- every relationship() in persistence/relational/"
        "models.py must declare lazy= explicitly. The default "
        "`lazy=\"select\"` triggers sync SQL on attribute access, which "
        "trips MissingGreenlet under async SQLAlchemy. Use "
        "`lazy=\"raise\"` as the safe default; `lazy=\"selectin\"` "
        "where eager loading is deliberately wanted. Offenders:\n  "
        + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-14.b -- domain DTOs are constructed by explicit mappers, not
# from_attributes against ORM rows
# ─────────────────────────────────────────────────────────────────────
#
# `from_attributes=True` on a Pydantic model tells `model_validate(src)`
# to read every field via `getattr(src, field_name)`. When the source
# is a SQLAlchemy ORM row and any field name overlaps with a
# relationship on that row, the implicit getattr can trigger lazy IO --
# the exact trap that caused this codebase's MissingGreenlet
# regressions. The senior-engineer pattern, agreed across Cosmic Python
# (Percival/Gregory), Klaviyo Engineering, Khalil Stemmler's DDD
# series, and the FastAPI / SQLAlchemy maintainers: hand-write the
# ORM->DTO mapping at the repository boundary. The mapper is a named
# seam where every field that crosses the persistence/domain boundary
# is visible.
#
# This law enforces: any Pydantic model whose name suggests a domain
# DTO (Response / Read / DTO suffix or pattern) must NOT set
# `from_attributes=True`. Construction is via explicit mapper only.


_DTO_NAME_PATTERNS = (
    "Response",  # repository return types
    "Read",      # alternative naming
    "DTO",       # generic suffix
)


def _is_dto_name(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in _DTO_NAME_PATTERNS)


def _has_from_attributes_true(cls: ast.ClassDef) -> bool:
    """True if the class assigns model_config = ConfigDict(from_attributes=True)
    (or a similar literal-true at the from_attributes key)."""
    for body_node in cls.body:
        targets = (
            body_node.targets if isinstance(body_node, ast.Assign)
            else [body_node.target] if isinstance(body_node, ast.AnnAssign)
            else []
        )
        if not any(isinstance(t, ast.Name) and t.id == "model_config"
                   for t in targets):
            continue
        value = getattr(body_node, "value", None)
        if not isinstance(value, ast.Call):
            continue
        # match ConfigDict(...) or dict(...)
        for kw in value.keywords:
            if (
                kw.arg == "from_attributes"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                return True
    return False


def test_law_14b_dtos_do_not_use_from_attributes():
    """Output-shape DTOs (Response/Read/DTO) must not enable
    Pydantic ``from_attributes``.

    The ORM->domain seam is exactly where the implicit-IO trap lives:
    ``model_validate(orm_row)`` with ``from_attributes=True`` reads
    every field via ``getattr(row, name)``, and under async SQLAlchemy
    a getattr on an unloaded relationship triggers implicit IO ->
    MissingGreenlet. Output-shape DTOs ARE the seam: they're the type
    repositories return after reading rows. Construction goes through
    an explicit repository-side mapper instead (e.g.
    ``CacheRecordRepository._to_response``).

    Input-shape DTOs (``*Create``, ``*Update``, ``*Request``) are
    deliberately NOT covered by this law: they're constructed from
    upstream DTOs or caller-supplied data, never from raw ORM rows,
    so ``from_attributes=True`` is safe there. The naming-pattern
    filter (``_DTO_NAME_PATTERNS``) encodes that carve-out.
    """
    # Inspect every Pydantic model under core/models/ whose name fits
    # the output-shape DTO naming convention; flag any that still
    # set from_attributes.
    models_dir = SRC_APP / "core" / "models"
    offenders: List[str] = []
    for path in _py_files(models_dir):
        tree = _parse(path)
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            if not _is_dto_name(cls.name):
                continue
            if _has_from_attributes_true(cls):
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}::{cls.name}")
    assert not offenders, (
        "LAW-14.b -- output-shape DTOs (classes named *Response, "
        "*Read, *DTO) must not set `from_attributes=True`. "
        "`from_attributes` makes `model_validate(row)` read every "
        "field via getattr on the source, and under async SQLAlchemy "
        "a getattr on an unloaded relationship triggers implicit IO "
        "-> MissingGreenlet. Construct output DTOs via an explicit "
        "mapper at the repository boundary instead. (Input DTOs like "
        "*Create / *Update are unaffected by this rule -- they're "
        "constructed from upstream DTOs, never from raw ORM rows.) "
        "Offenders:\n  " + "\n  ".join(offenders)
    )


# ─────────────────────────────────────────────────────────────────────
# LAW-17 — Retrieval composition discipline
# ─────────────────────────────────────────────────────────────────────

_HYBRID_PATH = (
    REPO_ROOT / "src" / "rag_backend" / "core" / "rag" / "retrieval"
    / "retrievers" / "hybrid_rrf.py"
)
_WORKER_ENTRYPOINT = (
    REPO_ROOT / "src" / "rag_backend" / "entrypoints" / "worker.py"
)
_RUNTIME_FILES = [
    REPO_ROOT / "src" / "rag_backend" / "runtime" / "container.py",
    REPO_ROOT / "src" / "rag_backend" / "runtime" / "local_compute.py",
]


def test_law_17a_hybrid_imports_no_concrete_retriever():
    """LAW-17.a — `hybrid_rrf.py` composes against `RetrieverProtocol`
    only; it never imports a concrete `*Retriever` class. Concrete-
    class dependence would couple the composite to the primitives."""
    tree = ast.parse(_HYBRID_PATH.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                name = alias.name
                if name.endswith("Retriever") and name != "RetrieverProtocol":
                    offenders.append(f"{node.module}.{name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if ".retrievers." in alias.name and not alias.name.endswith(
                    "retriever_protocol"
                ):
                    offenders.append(alias.name)
    assert not offenders, (
        "LAW-17.a — hybrid_rrf.py must import only RetrieverProtocol, "
        "never a concrete retriever:\n  " + "\n  ".join(offenders)
    )


def test_law_17b_hybrid_primitives_registry_excludes_hybrid_rrf():
    """LAW-17.b — at the sole composition site (the worker composition
    root, `entrypoints/worker.py::_compose_retrieval_bundle`), the dict
    literal handed to `HybridRRFRetriever(retrievers=...)` does not
    contain a `"hybrid_rrf"` key: the composition-root second line of
    defense on top of the `HybridRRFParams` validator."""
    tree = ast.parse(_WORKER_ENTRYPOINT.read_text(encoding="utf-8"))
    composition_found = False
    offenders = []
    # Map assignment name -> dict literal so the registry can be handed
    # over via a named variable (`primitive_retrievers` in current code).
    dict_literals = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    dict_literals[tgt.id] = node.value
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "HybridRRFRetriever"):
            continue
        composition_found = True
        for kw in node.keywords:
            if kw.arg != "retrievers":
                continue
            value = kw.value
            if isinstance(value, ast.Name):
                value = dict_literals.get(value.id)
            if isinstance(value, ast.Dict):
                for key in value.keys:
                    if isinstance(key, ast.Constant) and key.value == "hybrid_rrf":
                        offenders.append(
                            "primitives registry contains 'hybrid_rrf'"
                        )
    assert composition_found, (
        "LAW-17.b — HybridRRFRetriever is composed at the worker "
        "composition root (entrypoints/worker.py); the composition "
        "call was not found there."
    )
    assert not offenders, (
        "LAW-17.b — the hybrid's primitives registry must exclude "
        "'hybrid_rrf':\n  " + "\n  ".join(offenders)
    )


def test_law_17c_engines_are_not_container_providers():
    """LAW-17.c — no `providers.Singleton(...)` / `providers.Factory(...)`
    in `runtime/container.py` or `runtime/local_compute.py` references a
    retrieval engine (`*Retriever`, `CrossEncoderReranker`). Engines are
    composed per-bundle at the worker composition root, not provided by
    the container."""
    engine_names = {"CrossEncoderReranker"}
    offenders = []
    for path in _RUNTIME_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_provider = (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "providers"
                and func.attr in {"Singleton", "Factory", "Resource"}
            )
            if not is_provider:
                continue
            for arg in ast.walk(node):
                if isinstance(arg, ast.Name) and (
                    arg.id.endswith("Retriever") or arg.id in engine_names
                ):
                    offenders.append(
                        f"{path.name}: provider references {arg.id}"
                    )
    assert not offenders, (
        "LAW-17.c — retrieval engines must not be container providers:"
        "\n  " + "\n  ".join(offenders)
    )