"""Typed synonym table for query-expansion at retrieval time.
"""
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field


class SynonymTable(BaseModel):
    """A versioned mapping of canonical surface forms to their expansions."""
    model_config = ConfigDict(frozen=True)

    version: str = Field(..., description="Table version -- distinct from corpus version.")
    domain: str = Field(..., description="The corpus domain this table targets.")
    entries: Mapping[str, Sequence[str]] = Field(
        default_factory=dict,
        description="Canonical-form to list-of-equivalents. Keys are pre-normalized.",
    )