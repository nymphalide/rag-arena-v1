"""Custom import-linter contract: the `# rag-tier:` gradient (LAW-2.a).

`core/rag/` has an internal purity gradient -- the **tier** -- with two
positions, `inner` and `outer`, plus an off-axis `none` for DTO
modules. Each operation module declares its tier in an inert top-of-file
comment, `# rag-tier: inner|outer|none`. The gradient rule (LAW-2):

    an `inner`-tier module never imports an `outer`-tier module.

An off-axis (`none`) module is treated as `inner` for this check -- it
may be imported by either ring and may not itself import an `outer`
module.

Stock import-linter contract types key on package paths; they cannot
read a source comment. This contract type does: it scans every module
under the configured `core/rag/` root, parses its `# rag-tier:` marker,
and forbids the one illegal direction.

LAW-2.b (every operation module *has* a well-formed marker; every DTO
module carries `none`) is a separate, AST-based check in
`tests/architecture/test_invariants.py` -- this contract assumes the
markers are well-formed and only enforces the import arrow.

Registered in `.importlinter` as:

    [importlinter:contract:law-2a-rag-tier-gradient]
    name = LAW-2.a -- core/rag inner-tier never imports outer-tier
    type = tests.architecture.rag_tier_contract.RagTierContract
    rag_root = rag_backend.core.rag

Authored against import-linter 2.11.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

from grimp import ImportGraph

from importlinter.application import output
from importlinter.domain import fields
from importlinter.domain.contract import Contract, ContractCheck


_MARKER_RE = re.compile(r"^#\s*rag-tier:\s*(inner|outer|none)\b")


def _module_to_path(
    module_name: str, root_module: str, root_path: Path
) -> Optional[Path]:
    """Resolve a dotted module name to its .py file on disk."""
    rel = module_name[len(root_module) + 1:].replace(".", "/")
    candidate = root_path / f"{rel}.py"
    if candidate.is_file():
        return candidate
    pkg_init = root_path / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return None


def _read_tier(path: Path) -> Optional[str]:
    """Return the declared tier of a module file, or None if unmarked.

    An unmarked module is not an operation and not a DTO -- it is
    skipped by this contract (LAW-2.b's AST test asserts every
    operation/DTO module *does* carry a marker)."""
    for line in path.read_text(encoding="utf-8").splitlines()[:5]:
        m = _MARKER_RE.match(line.strip())
        if m:
            return m.group(1)
    return None


class RagTierContract(Contract):
    """Forbid `inner`-tier modules from importing `outer`-tier modules.

    `none` (off-axis DTO) is treated as `inner`: it may be imported by
    either ring and may not import an `outer` module.
    """

    rag_root = fields.StringField()

    def check(self, graph: ImportGraph, verbose: bool) -> ContractCheck:
        root_module = str(self.rag_root)
        # On-disk root for the configured rag package. This file is
        # tests/architecture/<here>; the repo root is two parents up.
        repo_root = Path(__file__).resolve().parents[2]
        root_path = repo_root / Path(root_module.replace(".", "/"))

        # Map every marked module under the rag root to its tier.
        tiers: Dict[str, str] = {}
        for module_name in graph.modules:
            if module_name != root_module and not module_name.startswith(
                root_module + "."
            ):
                continue
            path = _module_to_path(module_name, root_module, root_path)
            if path is None:
                continue
            tier = _read_tier(path)
            if tier is not None:
                tiers[module_name] = tier

        # `none` collapses to `inner` for the arrow check.
        def effective(name: str) -> str:
            return "inner" if tiers[name] == "none" else tiers[name]

        violations: List[Dict[str, str]] = []
        for importer in sorted(tiers):
            if effective(importer) != "inner":
                continue
            output.verbose_print(
                verbose,
                f"Checking rag-tier imports out of {importer}...",
            )
            for imported in sorted(
                graph.find_modules_directly_imported_by(importer)
            ):
                if tiers.get(imported) == "outer":
                    violations.append(
                        {"importer": importer, "imported": imported}
                    )

        return ContractCheck(
            kept=not violations,
            metadata={"violations": violations},
        )

    def render_broken_contract(self, check: ContractCheck) -> None:
        output.print_error(
            "inner-tier (or off-axis `none`) modules must not import "
            "outer-tier modules -- LAW-2.a:"
        )
        output.new_line()
        for v in check.metadata["violations"]:
            output.print_error(
                f"  {v['importer']} -> {v['imported']}", bold=False
            )
            output.new_line()