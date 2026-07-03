"""Boot-time loader for the retrieval-side ontology.
"""
import json
from pathlib import Path

from rag_backend.config.paths import ONTOLOGY_PATH
from rag_backend.core.models.ontology import Ontology


def _load_ontology_impl(path: Path = ONTOLOGY_PATH) -> Ontology:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Ontology.model_validate(data)
