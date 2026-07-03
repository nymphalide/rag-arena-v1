"""Typed ontology model for zero-shot concept extraction."""
from pydantic import BaseModel, Field, field_validator


class ConceptCategory(BaseModel):
    """A single concept category -- one kind-of-thing in the legal domain."""
    name: str = Field(..., description="The category's canonical identity string.")


class Ontology(BaseModel):
    """A versioned set of concept categories for zero-shot extraction."""
    domain: str = Field(..., description="The corpus domain this ontology covers.")
    version: str = Field(..., description="Ontology version -- distinct from corpus version.")
    description: str = Field(default="", description="Human-readable purpose note.")
    categories: list[ConceptCategory] = Field(
        default_factory=list,
        description="The concept categories the NER stage may emit.",
    )

    @field_validator("categories", mode="before")
    @classmethod
    def _accept_flat_strings(cls, v: object) -> object:
        """Accept a flat list of name strings as shorthand for categories."""
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            return [{"name": x} for x in v]
        return v

    @property
    def category_names(self) -> list[str]:
        """The flat category-name list the NER gateway consumes as labels."""
        return [c.name for c in self.categories]