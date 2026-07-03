# rag-tier: outer
import asyncio
import logging
from collections import Counter
from typing import Dict, List

import numpy as np
from pydantic import BaseModel, Field
from sklearn.cluster import HDBSCAN

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.task_configs import ClusteringProfile
from rag_backend.core.ports.inference import EmbeddingPort
from rag_backend.core.rag.ingestion.graph_dto import (
    BelongsToEdge,
    CategoryNode,
    ConceptNode,
    MentionsEdge,
    RawConcept,
)

logger = logging.getLogger(__name__)


class ConceptResult(BaseModel):
    """DTO ensuring the orchestrator receives the exact attributes it expects."""
    concepts: List[ConceptNode] = Field(default_factory=list)
    categories: List[CategoryNode] = Field(default_factory=list)
    mentions_edges: List[MentionsEdge] = Field(default_factory=list)
    belongs_to_edges: List[BelongsToEdge] = Field(default_factory=list)


class ConceptResolver:
    """
    Concept resolution via HDBSCAN over dense embeddings.
    """

    def __init__(
        self,
        embedder: EmbeddingPort,
        embedding_profile: VectorStrategyConfig,
        clustering_profile: ClusteringProfile,
    ):
        self._embedder = embedder
        self.embedding_profile = embedding_profile
        self.config = clustering_profile.model_dump()

    async def resolve_concepts(self, raw_concepts: List[RawConcept]) -> ConceptResult:
        if not raw_concepts:
            return ConceptResult()

        unique_forms = sorted(set(c.surface_form for c in raw_concepts))

        # Pre-compute dominant categories to prevent O(N * U) CPU thrashing.
        category_map = {
            form: self._get_dominant_category(form, raw_concepts)
            for form in unique_forms
        }

        # Prepend the category to each form to create a semantic anchor.
        # e.g., "Institutie: politia rutiera" instead of just "politia rutiera"
        prefixed_forms = [
            f"{category_map[form]}: {form}"
            for form in unique_forms
        ]

        try:
            embeddings = await self._embedder.embed(
                texts=prefixed_forms,
                profile=self.embedding_profile,
                mode=EmbeddingMode.QUERY,
            )
        except Exception as e:
            logger.warning(
                f"Batch embedding failed during concept resolution: {e}. "
                "Returning empty result."
            )
            return ConceptResult()

        # Filter out None values in case the adapter returned None for
        # specific entries (e.g., empty strings). Prevents np.array crashes.
        valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
        valid_embeddings = [embeddings[i] for i in valid_indices]
        valid_unique_forms = [unique_forms[i] for i in valid_indices]

        if not valid_embeddings:
            logger.warning(
                "All embeddings were None during concept resolution. "
                "Returning empty result."
            )
            return ConceptResult()

        matrix = np.array(valid_embeddings)

        return await asyncio.to_thread(
            self._sync_resolve, raw_concepts, valid_unique_forms, matrix
        )

    def _sync_resolve(
        self,
        raw_concepts: List[RawConcept],
        unique_forms: List[str],
        matrix: np.ndarray,
    ) -> ConceptResult:
        """Execute HDBSCAN clustering or gracefully bypass for small datasets."""
        min_cluster_size = self.config.get("min_cluster_size", 2)

        # Guard against HDBSCAN sample-size ValueError.
        if len(unique_forms) < min_cluster_size:
            logger.info(
                f"Batch size ({len(unique_forms)}) < min_cluster_size "
                f"({min_cluster_size}). Bypassing HDBSCAN."
            )
            return self._manual_resolution(raw_concepts, unique_forms)

        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=self.config.get("min_samples", 1),
            metric=self.config.get("metric", "cosine"),
        )

        try:
            cluster_labels = clusterer.fit_predict(matrix)
        except ValueError as e:
            logger.warning(f"HDBSCAN fit failed: {e}. Falling back to manual resolution.")
            return self._manual_resolution(raw_concepts, unique_forms)

        result = ConceptResult()
        clusters: Dict[str, List[str]] = {}
        category_set = set()

        for idx, cluster_label in enumerate(cluster_labels):
            cluster_key = f"noise_{idx}" if cluster_label == -1 else str(cluster_label)
            clusters.setdefault(cluster_key, []).append(unique_forms[idx])

        for cluster_key, forms in clusters.items():
            canonical_name = min(forms, key=len)
            category_name = self._get_dominant_category(canonical_name, raw_concepts)

            result.concepts.append(
                ConceptNode(name=canonical_name, surface_forms=sorted(set(forms)))
            )

            category_set.add(category_name)

            result.belongs_to_edges.append(
                BelongsToEdge(
                    source_concept_name=canonical_name,
                    target_category_name=category_name,
                )
            )

            for raw in raw_concepts:
                if raw.surface_form in forms:
                    result.mentions_edges.append(
                        MentionsEdge(
                            source_unit_id=raw.source_unit_id,
                            target_concept_name=canonical_name,
                            extracted_text=raw.surface_form,
                        )
                    )

        result.categories = [CategoryNode(name=cat) for cat in sorted(category_set)]
        return result

    def _manual_resolution(
        self, raw_concepts: List[RawConcept], unique_forms: List[str],
    ) -> ConceptResult:
        """Preserve data by creating 1:1 ConceptNodes when clustering is impossible."""
        result = ConceptResult()
        category_set = set()

        for form in unique_forms:
            dominant_cat = self._get_dominant_category(form, raw_concepts)

            result.concepts.append(ConceptNode(name=form, surface_forms=[form]))
            category_set.add(dominant_cat)

            result.belongs_to_edges.append(
                BelongsToEdge(
                    source_concept_name=form,
                    target_category_name=dominant_cat,
                )
            )

            for raw in raw_concepts:
                if raw.surface_form == form:
                    result.mentions_edges.append(
                        MentionsEdge(
                            source_unit_id=raw.source_unit_id,
                            target_concept_name=form,
                            extracted_text=form,
                        )
                    )

        result.categories = [CategoryNode(name=cat) for cat in sorted(category_set)]
        return result

    @staticmethod
    def _get_dominant_category(canonical_name: str, raw_concepts: List[RawConcept]) -> str:
        relevant = [c.category_name for c in raw_concepts if c.surface_form == canonical_name]
        return Counter(relevant).most_common(1)[0][0] if relevant else "General"