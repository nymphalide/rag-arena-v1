"""Domain DTOs for the Qdrant inspection surface.
"""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.unit_type import UnitType


class VectorPointSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    point_id: str
    unit_id: str
    vector_type: str  # 'content' | 'question'; matches the payload key.
    parent_id: Optional[str] = None
    unit_type: Optional[UnitType] = None
    text_hash: Optional[str] = None


class VectorSlot(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    output_kind: VectorOutputKind
    dimensions: Optional[int] = None


class VectorCollectionDescription(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection_name: str
    points_count: int
    slots: List[VectorSlot]