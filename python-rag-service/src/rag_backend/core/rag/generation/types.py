# rag-tier: none
"""Public DTO surface for the generation stage.
"""
from typing import List, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from rag_backend.core.models.inference.profiles import GenerationStrategyConfig
from rag_backend.core.models.law_unit import LawUnitResponse
from rag_backend.core.rag.retrieval.types import RetrievedChunk
from rag_backend.core.rag.walks.types import WalkEdge, WalkSpec


_DEFAULT_CHUNK_COUNT = 3
"""Top-K chunks from the source RunCard fed into the generation prompt.

Sized for diagnostic-workbench latency / token economics: 3 chunks
at typical Romanian legal-paragraph size give the LLM enough material
to ground a multi-clause answer without paying for 10 retrievals'
worth of context. Configurable per-call via
``GenerationConfig.chunk_count`` (1..10).
"""


def _default_context_spec() -> WalkSpec:
    """Build the default ``WalkSpec`` for generation context expansion.

    Factory rather than module-level constant because Pydantic's
    ``default_factory`` semantics expect a callable; the resulting
    ``WalkSpec`` is frozen and could in principle be shared, but the
    factory shape is what the field machinery wants.
    """
    return WalkSpec(
        strategy="ancestors_descendants_and_references",
        max_depth_per_edge={
            WalkEdge.PART_OF_UP: 8,
            WalkEdge.PART_OF_DOWN: 0,
            WalkEdge.REFERENCES: 1,
        },
        max_units=30,
        dedupe="across_directions",
    )


# =============================================================================
# Input contract
# =============================================================================


class GenerationConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_run_card_workflow_id: str = Field(
        ...,
        description=(
            "The DBOS workflow id of a completed retrieve_* run. The "
            "workflow's RunCard supplies the query and the candidate "
            "chunks; generation slices ``card.chunks[: chunk_count]`` "
            "as the seed set."
        ),
    )
    profile: GenerationStrategyConfig = Field(
        ...,
        discriminator="type",
        description=(
            "The discriminated GenerationStrategyConfig. The same "
            "shape ``InferenceService.generate`` accepts; routes to "
            "the right gateway via ``type`` (network / in-process)."
        ),
    )
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for the profile (parallel-name pattern). "
            "Persisted alongside the profile snapshot in "
            "``GenerationResult`` so consumers (UI inspection, "
            "comparison views) display the human-readable name "
            "without reverse-lookup over the catalog."
        ),
    )
    chunk_count: int = Field(
        default=_DEFAULT_CHUNK_COUNT,
        ge=1,
        le=10,
        description=(
            "How many top chunks from the source RunCard to feed "
            "into the prompt. Upper bound caps prompt-token blowout "
            "on the largest cases; lower bound rules out the empty-"
            "context case (a generation with zero excerpts is just "
            "a model query, which this stage is not for)."
        ),
    )
    context_spec: WalkSpec = Field(
        default_factory=_default_context_spec,
        description=(
            "WalkSpec governing per-chunk structural expansion. "
            "Default is ancestors-only-up + outgoing-refs-one-hop, "
            "no descendants -- see module docstring for the rationale."
        ),
    )


# =============================================================================
# Engine I/O
# =============================================================================


class ChunkWithNeighbours(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: RetrievedChunk = Field(
        ...,
        description=(
            "The seed chunk from the source RunCard. Carries the "
            "retrieval score the prompt cites and the unit_id the "
            "LLM references in its answer."
        ),
    )
    ancestors: Sequence[LawUnitResponse] = Field(
        default_factory=tuple,
        description=(
            "PART_OF chain above the seed, outermost-first. Empty "
            "when the seed is a root unit (no chapter / section "
            "above it)."
        ),
    )
    references: Sequence[LawUnitResponse] = Field(
        default_factory=tuple,
        description=(
            "Direct outgoing :REFERENCES targets of the seed, "
            "lex-sorted by id. Empty when the seed cites nothing."
        ),
    )


# =============================================================================
# Run output
# =============================================================================


class GenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str = Field(
        ...,
        description=(
            "The query the source RunCard ran under. Carried here "
            "for self-containment -- inspection callers do not have "
            "to refetch the source card."
        ),
    )
    response: str = Field(
        ...,
        description="The LLM's completion text. Verbatim from the gateway.",
    )
    prompt_snapshot: str = Field(
        ...,
        description=(
            "The exact prompt sent to the LLM. Carried so the "
            "inspection UI can show the prompt the model saw, "
            "including the structural rendering of every "
            "ChunkWithNeighbours."
        ),
    )
    profile_snapshot: GenerationStrategyConfig = Field(
        ...,
        discriminator="type",
        description=(
            "The generation profile under which this run executed. "
            "Snapshot, not reference: changing the catalog entry "
            "named ``profile_name`` does not retroactively change "
            "what a completed card shows."
        ),
    )
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for the profile at the time the run "
            "submitted (parallel-name pattern). Persisted alongside "
            "the profile snapshot so the UI shows the human name."
        ),
    )
    source_run_card_workflow_id: str = Field(
        ...,
        description=(
            "The DBOS workflow id of the source retrieve_* run. "
            "Identifies the upstream card whose chunks this "
            "generation cites; consumers join on this to render the "
            "(retrieval, generation) pair."
        ),
    )
    chunks_with_neighbours: Sequence[ChunkWithNeighbours] = Field(
        ...,
        description=(
            "The full context envelope: every seed chunk fed into "
            "the prompt, with its ancestors and references. Carried "
            "in the result so the UI does not re-walk + re-hydrate "
            "to render the prompt explainer."
        ),
    )
    latency_ms: int = Field(
        ...,
        ge=0,
        description=(
            "Wall-clock time of the LLM call alone, in milliseconds. "
            "Measured at the Generator engine boundary -- excludes "
            "step framework overhead, walks, and hydration. Diagnostic "
            "surface; not currently used for cross-card comparison."
        ),
    )
    schema_version: Literal["1"] = "1"