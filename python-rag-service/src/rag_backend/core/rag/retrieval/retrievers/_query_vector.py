# rag-tier: none
"""Wrap embedder raw output as the typed ``QueryVector`` discriminated union.
"""
from typing import Any

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.rag.retrieval.types import (
    DenseQueryVector,
    MultivectorQueryVector,
    QueryVector,
    SparseQueryVector,
)


def to_query_vector(embedded: Any, output_kind: VectorOutputKind) -> QueryVector:
    """Return the typed ``QueryVector`` matching ``output_kind``.
    """
    match output_kind:
        case VectorOutputKind.DENSE:
            return DenseQueryVector(values=embedded)
        case VectorOutputKind.MULTIVECTOR:
            return MultivectorQueryVector(values=embedded)
        case VectorOutputKind.SPARSE:
            return SparseQueryVector(values=embedded)