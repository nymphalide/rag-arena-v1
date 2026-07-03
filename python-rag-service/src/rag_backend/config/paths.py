from pathlib import Path

_MARKER = ".project-root"


def _find_project_root() -> Path:
    for directory in Path(__file__).resolve().parents:
        if (directory / _MARKER).is_file():
            return directory
    raise RuntimeError(
        f"Project-root marker {_MARKER!r} not found above {__file__}. "
        f"The repository must contain a {_MARKER!r} file at its root."
    )


# --- The anchor ---
PROJECT_ROOT: Path = _find_project_root()

# --- First-level directories composed from the anchor ---
DATA_DIR: Path = PROJECT_ROOT / "data"
CONFIG_DIR: Path = PROJECT_ROOT / "src" / "rag_backend" / "config"

ONTOLOGY_PATH: Path = DATA_DIR / "ontology.json"

# The synonym table for retrieval-side query expansion. Loaded once
# at worker boot onto the SynonymExpander engine.
SYNONYMS_PATH: Path = DATA_DIR / "synonyms.yaml"

# The preset YAML source. The preset *loader* lives in resolution/;
# this is only the path to the source file it reads.
PRESETS_FILE: Path = CONFIG_DIR / "presets.yaml"

CORPUS_DIR: Path = DATA_DIR / "raw_text"
CORPUS_MANIFEST: Path = DATA_DIR / "manifest.json"