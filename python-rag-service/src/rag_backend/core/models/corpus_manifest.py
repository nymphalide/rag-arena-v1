"""Domain model for the corpus snapshot's provenance schema."""
from datetime import datetime
from typing import Dict

from pydantic import BaseModel, Field, HttpUrl


class CorpusManifest(BaseModel):
    """Versioned snapshot of the input corpus.
    """
    corpus_id: str = Field(
        ...,
        description="Stable identifier for the corpus (e.g., 'codul_rutier')",
    )
    version_hash: str = Field(
        ...,
        description="Canonical hash identifying this specific dataset version",
    )
    fetch_date: datetime = Field(
        ...,
        description="When this corpus snapshot was acquired",
    )
    source_url: HttpUrl = Field(
        ...,
        description="The authoritative origin of the raw text",
    )
    files: Dict[str, str] = Field(
        ...,
        description=(
            "Mapping of relative file names (e.g., 'capitolul_1.txt') "
            "to their SHA-256 content hashes"
        ),
    )