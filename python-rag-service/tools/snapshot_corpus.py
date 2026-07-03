"""snapshot_corpus.py -- author the corpus provenance manifest.

The corpus manifest (`data/manifest.json`) is the *identity* of a
corpus version: which legal-text files compose it, and their SHA-256
checksums. `version_hash` -- the content-address of the whole snapshot
-- is hashed into every Qdrant cache key (LAW-13), so the manifest is
load-bearing for cache correctness, not a convenience file.

Authoring the manifest is a deliberate, conscious act, kept OUT of the
ingestion path: `ingest` *consumes* a committed manifest and
`ManifestValidator.verify` checks the live files still match it. If
ingestion regenerated the manifest each run, `verify` would always
trivially pass and detect nothing -- the invariant would be hollow.
This tool is that deliberate act, and lives in `tools/` (dev tooling,
outside `src/`, alongside generate_skeleton.py) for exactly that
reason.

Two scales, one concept:
  - dev iteration on a chapter subset:
        python tools/snapshot_corpus.py --only capitolul1.txt
    writes a manifest covering just that file. The other chapters may
    sit in the corpus directory un-snapshotted -- they are out of scope
    for this corpus version, and `verify` (which is manifest-
    authoritative -- it hashes only the files the manifest names) does
    not treat them as drift.
  - the real, full snapshot:
        python tools/snapshot_corpus.py --source-url https://...
    covers every *.txt in the corpus directory.

`version_hash` is DERIVED, never typed by hand: it is the SHA-256 of
the sorted per-file `name:hash` lines. Same files + same content =>
same version_hash, deterministically. Editing any file, or changing
the file set, changes version_hash -- which is exactly the
cache-invalidation signal LAW-13 wants.

Run from anywhere; paths resolve via the `.project-root` anchor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# tools/ is outside src/; make the package importable so we can reuse
# the single source of truth for corpus paths (config/paths.py) rather
# than recomposing them here.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.rag_backend.config.paths import CORPUS_DIR, CORPUS_MANIFEST  # noqa: E402


def _sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive_version_hash(files: dict[str, str]) -> str:
    """Content-address the whole snapshot.

    The version hash is the SHA-256 of the sorted `name:hash` lines --
    deterministic in the file set and their content, independent of
    filesystem listing order. This is the value LAW-13 folds into the
    Qdrant cache key.
    """
    canonical = "\n".join(f"{name}:{files[name]}" for name in sorted(files))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(
    corpus_id: str,
    source_url: str,
    only: list[str] | None,
) -> dict:
    """Compose the manifest dict for the corpus directory.

    `only`, when given, restricts the snapshot to the named files (dev
    iteration on a subset). When None, every *.txt in CORPUS_DIR is
    included (the full snapshot).
    """
    if not CORPUS_DIR.is_dir():
        raise SystemExit(f"Corpus directory not found: {CORPUS_DIR}")

    if only:
        selected: list[Path] = []
        for name in only:
            candidate = CORPUS_DIR / name
            if not candidate.is_file():
                raise SystemExit(
                    f"--only named '{name}', but {candidate} does not exist."
                )
            selected.append(candidate)
    else:
        selected = sorted(CORPUS_DIR.glob("*.txt"))
        if not selected:
            raise SystemExit(f"No *.txt files found in {CORPUS_DIR}.")

    files = {p.name: _sha256_file(p) for p in selected}
    version_hash = _derive_version_hash(files)

    return {
        "corpus_id": corpus_id,
        "version_hash": version_hash,
        "fetch_date": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Author the corpus provenance manifest (data/manifest.json).",
    )
    parser.add_argument(
        "--corpus-id",
        default="codul_rutier",
        help="Stable identifier for the corpus (default: codul_rutier).",
    )
    parser.add_argument(
        "--source-url",
        default="https://legislatie.just.ro/Public/DetaliiDocument/37315",
        help="Authoritative origin of the raw legal text.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="FILENAME",
        help=(
            "Restrict the snapshot to these files (dev iteration on a "
            "chapter subset). Omit to snapshot every *.txt in the "
            "corpus directory."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing manifest without prompting.",
    )
    args = parser.parse_args()

    if CORPUS_MANIFEST.exists() and not args.force:
        answer = input(
            f"{CORPUS_MANIFEST} already exists. Overwrite? [y/N] "
        ).strip().lower()
        if answer != "y":
            print("Aborted; existing manifest left untouched.")
            return

    manifest = build_manifest(
        corpus_id=args.corpus_id,
        source_url=args.source_url,
        only=args.only,
    )

    CORPUS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    scope = (
        f"{len(manifest['files'])} file(s): {', '.join(sorted(manifest['files']))}"
    )
    print(f"Wrote {CORPUS_MANIFEST}")
    print(f"  corpus_id     {manifest['corpus_id']}")
    print(f"  version_hash  {manifest['version_hash']}")
    print(f"  scope         {scope}")


if __name__ == "__main__":
    main()