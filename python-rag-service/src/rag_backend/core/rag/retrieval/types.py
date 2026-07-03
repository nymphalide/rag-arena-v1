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

    ``expansions`` carries only the new variations produced by the
    synonym expander -- the normalized form is NOT prepended.
    Consumers that want both prepend ``normalized`` themselves; the
    contract keeps the expander honest about what it added (§1.9 of
    the retrieval handoff).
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

    All fields are Optional. The Qdrant adapter translates a filter
    with N non-None fields into N ``FieldCondition``s under one
    ``Filter(must=[...])``; an all-None filter translates to no
    Qdrant filter at all. Extending the filter to a new payload key
    is purely additive -- add the field, update the adapter.
    """
    model_config = ConfigDict(frozen=True)

    vector_type: Optional[str] = None
    parent_id: Optional[str] = None
    unit_type: Optional[UnitType] = None


class PrefetchSpec(BaseModel):
    """One lane of a Qdrant native-hybrid prefetch.

    Each lane is an independent search keyed against its own named
    vector slot and filtered by its own payload filter -- the Qdrant
    native hybrid does NOT implicitly partition by vector slot, so
    the ``vector_type`` payload filter is what keeps content-side
    and question-side points from mixing in a content-side hybrid.
    """
    model_config = ConfigDict(frozen=True)

    query_vector: QueryVector
    named_slot: str
    payload_filter: PayloadFilter
    limit: int = Field(ge=1)


class ScoredCandidate(BaseModel):
    """A single candidate id with its raw retriever score.

    The score's scale is intrinsic to the producing retriever and
    NOT comparable across retrievers. Cross-retriever comparability
    is delivered by the rerank / judge / RBO layers (§1.6 of the
    retrieval handoff).
    """
    model_config = ConfigDict(frozen=True)

    unit_id: str
    score: float


# =============================================================================
# Run-output DTOs
# =============================================================================


class RetrievedChunk(BaseModel):
    """One chunk in a run card's results list.

    ``score`` carries either the intrinsic retriever score
    (pre-rerank) or the cross-encoder logit (post-rerank); the
    card-level ``reranker_snapshot`` tells the consumer which scale
    they hold. Mutation is by ``model_copy(update={"score": s})``;
    the model is frozen so the rerank step's "swap the score" is
    explicit and immutable.
    """
    model_config = ConfigDict(frozen=True)

    unit_id: str
    content: str
    score: float
    unit_type: UnitType
    parent_id: Optional[str] = None


class CardMetrics(BaseModel):
    """Per-card metrics. Every field is Optional.

    A field is None when the run didn't produce it (no
    ``target_unit_id`` -> no ``reciprocal_rank``; ``--no-judge`` ->
    no judge scores). ``judge_profile_snapshot`` records the exact
    profile the judge ran under, consumed by ``compute_cross_metrics``'
    uniformity check.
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

    Diagnostics describe the *run* (score spread of the retrieved
    pool, etc.); metrics describe the *result quality*. The split
    keeps cross-card metric reasoning from accidentally consuming
    run-shape signals.
    """
    model_config = ConfigDict(frozen=True)

    score_spread: Optional[float] = None


class CrossCardMetrics(BaseModel):
    """Pairwise / aggregate metrics across multiple cards.

    Returned by ``compute_cross_metrics`` over a set of completed
    retrieve_* workflow ids. ``pairwise_rbo`` is keyed by the
    unordered pair of workflow ids (lex-ordered tuple);
    ``best_card_by_top_1_judge`` is the argmax workflow id under
    the reranker-uniformity precondition (§1.6).
    """
    model_config = ConfigDict(frozen=True)

    pairwise_rbo: Mapping[Tuple[str, str], float]
    best_card_by_top_1_judge: Optional[str] = None
    schema_version: Literal["1"] = "1"


class RunCard(BaseModel):
    """The durable output of one retrieve_* workflow.

    Identified upstream by the workflow id under which it was
    produced. ``reranker_snapshot`` records whether and which
    reranker ordered the chunks -- consumed by ``compute_cross_metrics``
    to validate reranker-setting uniformity across compared cards
    (§1.6 of the retrieval handoff).
    """
    model_config = ConfigDict(frozen=True)

    query: str
    recipe_snapshot: RetrieverConfig
    reranker_snapshot: Optional[InProcessRerankerProfile] = None
    chunks: Sequence[RetrievedChunk]
    metrics: CardMetrics
    diagnostics: CardDiagnostics
    shared: SharedRetrievalConfig
    schema_version: Literal["1"] = "1"