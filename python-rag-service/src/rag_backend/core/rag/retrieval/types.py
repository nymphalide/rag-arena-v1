# rag-tier: none
"""Public DTO surface for the retrieval stage.
"""
from typing import Annotated, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.inference.profiles import InProcessRerankerProfile
from rag_backend.core.models.retrieval_config import RetrieverConfig, SharedRetrievalConfig
from rag_backend.core.models.unit_type import UnitType


# =============================================================================
# Engine-internal DTOs
# =============================================================================


class ProcessedQuery(BaseModel):
    """The output of the query-processing stage.
    """
    model_config = ConfigDict(frozen=True)

    raw: str
    normalized: str
    expansions: Sequence[str] = Field(default_factory=tuple)
    concepts: Sequence[str] = Field(default_factory=tuple)


class DenseQueryVector(BaseModel):
    """Query-side dense vector."""
    model_config = ConfigDict(frozen=True)

    output_kind: Literal[VectorOutputKind.DENSE] = VectorOutputKind.DENSE
    values: List[float]


class MultivectorQueryVector(BaseModel):
    """Query-side multi-vector (token-level, late-interaction)."""
    model_config = ConfigDict(frozen=True)

    output_kind: Literal[VectorOutputKind.MULTIVECTOR] = VectorOutputKind.MULTIVECTOR
    values: List[List[float]]


class SparseQueryVector(BaseModel):
    """Query-side sparse vector keyed by token id."""
    model_config = ConfigDict(frozen=True)

    output_kind: Literal[VectorOutputKind.SPARSE] = VectorOutputKind.SPARSE
    values: Dict[int, float]


QueryVector = Annotated[
    Union[DenseQueryVector, MultivectorQueryVector, SparseQueryVector],
    Field(discriminator="output_kind"),
]


class PayloadFilter(BaseModel):
    """Payload-side filter for a Qdrant search.
    """
    model_config = ConfigDict(frozen=True)

    vector_type: Optional[str] = None
    parent_id: Optional[str] = None
    unit_type: Optional[UnitType] = None


class PrefetchSpec(BaseModel):
    """One lane of a Qdrant native-hybrid prefetch.
    """
    model_config = ConfigDict(frozen=True)

    query_vector: QueryVector
    named_slot: str
    payload_filter: PayloadFilter
    limit: int = Field(ge=1)


class ScoredCandidate(BaseModel):
    """A single candidate id with its raw retriever score.
    """
    model_config = ConfigDict(frozen=True)

    unit_id: str
    score: float


class ArmContribution(BaseModel):
    """One arm's contribution to a fused candidate: which arm, at what 1-indexed rank."""
    model_config = ConfigDict(frozen=True)

    arm: str
    rank: int = Field(ge=1)


class FusionProvenance(BaseModel):
    """Per-run record of which arms fed a fusion and where each surviving candidate ranked in each arm."""
    model_config = ConfigDict(frozen=True)

    arms: Sequence[str]
    per_chunk_contributions: Mapping[str, Sequence[ArmContribution]]


class FusionResult(BaseModel):
    """Return value of ``rrf_fuse`` and of ``HybridRRFRetriever.retrieve``: fused candidates paired with their arm provenance."""
    model_config = ConfigDict(frozen=True)

    candidates: Sequence[ScoredCandidate]
    provenance: FusionProvenance


# =============================================================================
# Run-output DTOs
# =============================================================================


class RetrievedChunk(BaseModel):
    """One chunk in a run card's results list.
    """
    model_config = ConfigDict(frozen=True)

    unit_id: str
    content: str
    score: float
    unit_type: UnitType
    parent_id: Optional[str] = None


class CardMetrics(BaseModel):
    """Per-card metrics. Every field is Optional.
    """
    model_config = ConfigDict(frozen=True)

    reciprocal_rank: Optional[float] = None
    hit_at_k: Optional[bool] = None
    top_1_judge_score: Optional[float] = None
    top_k_judge_scores: Optional[Sequence[float]] = None
    target_judge_score: Optional[float] = None
    judge_profile_snapshot: Optional[InProcessRerankerProfile] = None


class CardDiagnostics(BaseModel):
    """Per-card diagnostics, separated from metrics by purpose.
    """
    model_config = ConfigDict(frozen=True)

    score_spread: Optional[float] = None


class RunCardSummary(BaseModel):
    """Compact identification of one RunCard for cross-card comparison output."""
    model_config = ConfigDict(frozen=True)

    workflow_id: str
    recipe_name: str
    query: str
    cache_key: str


class CrossCardMetrics(BaseModel):
    """Pairwise / aggregate metrics across multiple cards.
    """
    model_config = ConfigDict(frozen=True)

    pairwise_rbo: Mapping[Tuple[str, str], float]
    summaries: Mapping[str, RunCardSummary] = Field(default_factory=dict)
    best_card_by_top_1_judge: Optional[str] = None
    schema_version: Literal["1", "2"] = "2"


class RunCard(BaseModel):
    """The durable output of one retrieve_* workflow.
    """
    model_config = ConfigDict(frozen=True)

    query: str
    recipe_snapshot: RetrieverConfig
    reranker_snapshot: Optional[InProcessRerankerProfile] = None
    chunks: Sequence[RetrievedChunk]
    metrics: CardMetrics
    diagnostics: CardDiagnostics
    shared: SharedRetrievalConfig
    fusion_provenance: Optional[FusionProvenance] = None
    schema_version: Literal["1", "2"] = "2"