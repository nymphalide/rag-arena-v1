"""Domain DTO for query-target relevance labels.
"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class LabelResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    normalized_query: str = Field(
        ...,
        description="The query in the form `normalize(raw_query)`.",
    )
    target_unit_id: str = Field(..., description="The LawUnit id the label refers to.")
    raw_query: str = Field(
        ...,
        description=(
            "The query as originally entered. Stored so labels survive "
            "normalization-rule evolution -- the normalized form is "
            "re-derivable."
        ),
    )
    workflow_id: str = Field(
        ...,
        description="DBOS workflow id of the first run that wrote the label.",
    )
    recipe_name: str = Field(
        ...,
        description="Catalog recipe name of the first run that wrote the label.",
    )
    relevance: int = Field(
        default=1,
        ge=0,
        description="TREC graded scale: 0 not-relevant, 1 relevant, 2 highly relevant.",
    )
    created_at: Optional[datetime] = Field(
        default=None,
        description="Server insert timestamp; None on freshly-built (not-yet-persisted) instances.",
    )