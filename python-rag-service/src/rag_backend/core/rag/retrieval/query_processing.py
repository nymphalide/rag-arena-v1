# rag-tier: outer
from typing import List, Set

from rag_backend.core.models.ontology import Ontology
from rag_backend.core.models.synonyms import SynonymTable
from rag_backend.core.ports.inference import ExtractionPort
from rag_backend.core.rag.normalization import normalize, normalize_surface_form


class Normalizer:

    def normalize(self, text: str) -> str:
        """Return ``text`` in NFC form with legacy cedillas translated."""
        return normalize(text)


class SynonymExpander:

    def __init__(self, synonyms: SynonymTable) -> None:
        self._synonyms = synonyms

    def expand(self, normalized: str, max_expansions: int) -> List[str]:
        if max_expansions <= 0:
            return []
        entries = self._synonyms.entries.get(normalized, ())
        return list(entries[:max_expansions])


class QueryConceptExtractor:

    def __init__(self, extractor: ExtractionPort, ontology: Ontology) -> None:
        if not ontology.category_names:
            raise ValueError(
                "QueryConceptExtractor requires an Ontology with at least one "
                "category; got an empty category list."
            )
        self._extractor = extractor
        self._labels = ontology.category_names

    async def extract(self, normalized: str) -> List[str]:
        """Return de-duplicated normalized surface forms from ``normalized``."""
        batch = await self._extractor.extract([normalized], self._labels)
        if not batch:
            return []
        seen: Set[str] = set()
        out: List[str] = []
        for hit in batch[0]:
            surface_form = normalize_surface_form(hit["text"])
            if surface_form and surface_form not in seen:
                seen.add(surface_form)
                out.append(surface_form)
        return out