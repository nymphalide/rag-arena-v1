"""Domain DTOs for graph read-traversal and graph dump results.
"""
from typing import Any, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field


class ParentLookup(BaseModel):
    model_config = ConfigDict(frozen=True)

    exists: bool = Field(
        ...,
        description="True iff the input id matched a LawUnit node in the graph.",
    )
    parent_id: Optional[str] = Field(default=None)


class ChildrenLookup(BaseModel):
    model_config = ConfigDict(frozen=True)

    exists: bool = Field(
        ...,
        description="True iff the input id matched a LawUnit node in the graph.",
    )
    child_ids: Sequence[str] = Field(default_factory=tuple)


class OutgoingReferencesLookup(BaseModel):
    model_config = ConfigDict(frozen=True)

    exists: bool = Field(
        ...,
        description="True iff the input id matched a LawUnit node in the graph.",
    )
    target_ids: Sequence[str] = Field(default_factory=tuple)


class ConceptMentionsLookup(BaseModel):
    model_config = ConfigDict(frozen=True)

    exists: bool = Field(
        ...,
        description=(
            "True iff at least one Concept's surface_forms list "
            "contains the input form."
        ),
    )
    source_unit_ids: Sequence[str] = Field(default_factory=tuple)


# =============================================================================
# Whole-graph dump DTOs (for the NVL inspection surface)
# =============================================================================


class GraphNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    labels: Sequence[str]
    properties: Mapping[str, Any]


class GraphEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    type: str
    source: str
    target: str
    properties: Mapping[str, Any]


class GraphSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    nodes: Sequence[GraphNode]
    edges: Sequence[GraphEdge]