# rag-tier: none — DTO module, off the inner/outer gradient (LAW-2).
# Pure Pydantic types, shared vocabulary for operations on both rings.
"""Graph payload DTOs: nodes and edges for Neo4j ingestion.
"""
from typing import List

from pydantic import BaseModel, Field

from rag_backend.core.models.unit_type import UnitType


# ==========================================
# INTERMEDIATE PIPELINE DTOs
# ==========================================

class RawConcept(BaseModel):
    """An unresolved concept occurrence, output of concept_extractor.
    """
    surface_form: str = Field(..., description="Exact string found in text (e.g., 'amenzii')")
    category_name: str = Field(..., description="Ontology category name assigned by GLiNER (e.g., 'Sancțiuni')")
    source_unit_id: str = Field(..., description="The LawUnit ID where this was found")


# ==========================================
# GRAPH NODES
# ==========================================

class LawUnitNode(BaseModel):
    """Layer 1: The Skeleton.

    A lightweight routing node mapped 1:1 with Postgres.
    """
    id: str = Field(..., description="Canonical ID from Postgres (e.g., 'art_5')")
    unit_type: UnitType = Field(..., description="Enum defining the hierarchy level")


class ConceptNode(BaseModel):
    """Layer 2: The canonical concept produced by concept_resolver."""
    name: str = Field(..., description="The canonical concept name (cluster representative)")
    surface_forms: List[str] = Field(
        default_factory=list,
        description="Deduplicated, lexicographically sorted list of all "
                    "exact string variations.",
    )


class CategoryNode(BaseModel):
    """Layer 3: An ontology concept-category node."""
    name: str = Field(..., description="The category's canonical name (e.g., 'Infracțiuni')")


class ExternalLawNode(BaseModel):
    """Layer 1 Boundary: Represents legislation outside the Traffic Code.

    Acts as a deterministic trigger for the DSPy Web Search routing
    strategy.
    """
    id: str = Field(..., description="Normalized canonical ID (e.g., 'legea_286_2009')")
    name: str = Field(..., description="Full text match (e.g., 'Legea nr. 286/2009')")
    law_type: str = Field(..., description="Classification (e.g., 'Lege', 'Ordonanță', 'Regulament UE')")


# ==========================================
# GRAPH EDGES
# ==========================================

class ReferenceEdge(BaseModel):
    """Layer 1: Deterministic cross-reference ([:REFERENCES])."""
    source_id: str = Field(..., description="ID of the LawUnit making the citation")
    target_id: str = Field(..., description="ID of the referenced LawUnit")


class PartOfEdge(BaseModel):
    """Layer 1 Hierarchy: Structural parent-child relationship ([:PART_OF])."""
    child_id: str = Field(..., description="ID of the subordinate LawUnit (e.g., Paragraph)")
    parent_id: str = Field(..., description="ID of the parent LawUnit (e.g., Article)")


class MentionsEdge(BaseModel):
    """Layer 2: Semantic bridge from text to concept ([:MENTIONS])."""
    source_unit_id: str = Field(..., description="ID of the LawUnit")
    target_concept_name: str = Field(..., description="Name of the canonical ConceptNode")
    extracted_text: str = Field(..., description="The specific surface form that triggered this connection")


class BelongsToEdge(BaseModel):
    """Layer 3: Concept classification ([:BELONGS_TO])."""
    source_concept_name: str = Field(..., description="Name of the canonical ConceptNode")
    target_category_name: str = Field(..., description="Name of the CategoryNode")


class RefersToExternalEdge(BaseModel):
    """Layer 1 Boundary: LawUnit -> ExternalLawNode connection ([:REFERS_TO_EXTERNAL])."""
    source_unit_id: str = Field(..., description="ID of the internal LawUnit making the citation")
    target_external_id: str = Field(..., description="Normalized ID of the ExternalLawNode")


# ==========================================
# MASTER FACADE PAYLOAD
# ==========================================

class GraphPayload(BaseModel):
    """The final validated package the orchestrator hands to the Neo4j repository.

    Enforces a strict contract between the ingestion stage and the
    database layer.
    """
    # Nodes
    law_units: List[LawUnitNode] = Field(default_factory=list)
    concepts: List[ConceptNode] = Field(default_factory=list)
    categories: List[CategoryNode] = Field(default_factory=list)
    external_laws: List[ExternalLawNode] = Field(default_factory=list)

    # Edges
    reference_edges: List[ReferenceEdge] = Field(default_factory=list)
    part_of_edges: List[PartOfEdge] = Field(default_factory=list)
    mentions_edges: List[MentionsEdge] = Field(default_factory=list)
    belongs_to_edges: List[BelongsToEdge] = Field(default_factory=list)
    refers_to_external_edges: List[RefersToExternalEdge] = Field(default_factory=list)