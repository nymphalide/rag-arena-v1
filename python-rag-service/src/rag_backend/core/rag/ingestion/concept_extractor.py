# rag-tier: outer
"""Ingestion-time concept extractor."""
import logging
from typing import List

from rag_backend.core.models.law_unit import LawUnitCreate
from rag_backend.core.models.ontology import Ontology
from rag_backend.core.ports.inference import ExtractionPort
from rag_backend.core.rag.ingestion.graph_dto import RawConcept
from rag_backend.core.rag.normalization import normalize_surface_form

logger = logging.getLogger(__name__)


class ConceptExtractor:
    """Map batches of LawUnit content to source-joined RawConcepts.
    """

    def __init__(self, extractor: ExtractionPort, ontology: Ontology):
        self._extractor = extractor
        self._labels = ontology.category_names

    async def extract_batch(self, units: List[LawUnitCreate]) -> List[RawConcept]:
        """Extract concepts from each unit, joined to its source unit_id.
        """
        if not units:
            return []

        texts = [unit.content for unit in units]
        batch_results = await self._extractor.extract(texts, self._labels)

        raw_concepts: List[RawConcept] = []
        for unit, found in zip(units, batch_results):
            for hit in found:
                clean_text = normalize_surface_form(hit["text"])
                if clean_text:
                    raw_concepts.append(
                        RawConcept(
                            surface_form=clean_text,
                            category_name=hit["label"],
                            source_unit_id=unit.id,
                        )
                    )
        return raw_concepts