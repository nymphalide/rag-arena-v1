"""Boot-time loader for the retrieval-side synonym table.
"""
from pathlib import Path

import yaml

from rag_backend.config.paths import SYNONYMS_PATH
from rag_backend.core.models.synonyms import SynonymTable


def _load_synonyms_impl(path: Path = SYNONYMS_PATH) -> SynonymTable:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return SynonymTable.model_validate(data)