"""NamedVectors slot model -- one slot per VectorOutputKind."""
from typing import Optional, List, Dict

from pydantic import BaseModel, Field

from rag_backend.core.models.inference.enums import VectorOutputKind


class NamedVectors(BaseModel):
    multivector: Optional[List[List[float]]] = Field(
        default=None,
        description=(
            "Token-level vectors for late-interaction retrieval "
            "(e.g., ColBERT). Populated when a multivector profile ran."
        ),
    )
    dense_vector: Optional[List[float]] = Field(
        default=None,
        description="Single-vector dense embedding. Populated when a dense profile ran.",
    )
    sparse_vector: Optional[Dict[int, float]] = Field(
        default=None,
        description=(
            "Term-weighted sparse representation (e.g., BM25, SPLADE). "
            "Populated when a sparse profile ran."
        ),
    )

    def is_empty(self) -> bool:
        """True if no vectors were produced."""
        return (
            self.multivector is None
            and self.dense_vector is None
            and self.sparse_vector is None
        )


# VectorOutputKind -> NamedVectors slot name. The single source of
# truth for output-kind dispatch.
VECTOR_FIELD_FOR_KIND: Dict[VectorOutputKind, str] = {
    VectorOutputKind.MULTIVECTOR: "multivector",
    VectorOutputKind.DENSE: "dense_vector",
    VectorOutputKind.SPARSE: "sparse_vector",
}