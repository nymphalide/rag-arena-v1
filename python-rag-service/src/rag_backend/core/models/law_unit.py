"""Domain DTOs for the LawUnit row.
"""
from typing import Dict, Any, Optional

from pydantic import BaseModel, Field, ConfigDict

from rag_backend.core.models.unit_type import UnitType


class LawUnitBase(BaseModel):
    """Fields shared by every LawUnit representation."""
    id: str = Field(..., description="Canonical ID (e.g., 'art_102_alin_2')")
    content: str = Field(..., description="The actual legal text")
    unit_type: UnitType

    # Flexible metadata: breadcrumbs, chapter titles, etc.
    meta_info: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict()


class LawUnitCreate(LawUnitBase):
    """Write-side DTO used by the ingestion pipeline.
    """
    parent_id: Optional[str] = None
    model_config = ConfigDict(from_attributes=True)


class LawUnitResponse(LawUnitBase):
    """Read-side DTO used by the API.
    """
    parent_id: Optional[str] = None
    model_config = ConfigDict()