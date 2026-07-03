"""Ingestion-stage bundle of step-method providers.
"""
from dataclasses import dataclass

from rag_backend.service_layer.orchestrators.ingestion.steps import (
    GraphSteps,
    LawunitSteps,
    VectorSteps,
)


@dataclass(frozen=True)
class IngestionBundle:

    lawunits: LawunitSteps
    vectors: VectorSteps
    graph: GraphSteps
    collection_name_prefix: str