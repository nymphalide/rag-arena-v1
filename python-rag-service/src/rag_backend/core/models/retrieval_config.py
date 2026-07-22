"""Run-scoped typed configuration objects for the retrieval stage.
"""
from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_backend.core.models.inference.profiles import (
    InProcessRerankerProfile,
    VectorStrategyConfig,
)
from rag_backend.core.rag.walks.types import WalkSpec


# =============================================================================
# Query-processing config
# =============================================================================


class QueryProcessingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    normalize: bool = True
    expand_synonyms: bool = True
    extract_concepts: bool = True
    max_expansions: int = Field(default=5, ge=0)


# =============================================================================
# Recipe params -- one class per recipe, discriminated by `kind`
# =============================================================================


class DenseParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["dense"] = "dense"
    profile: VectorStrategyConfig = Field(discriminator="type")
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for ``profile`` (parallel-name pattern -- see "
            "module docstring). Set via ``named_profile`` at catalog "
            "construction; not user-overridable."
        ),
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description=(
            "Constant in the engine-internal multi-query RRF "
            "formula 1/(k+rank). Cormack 2009 §3 default."
        ),
    )


class SparseParams(BaseModel):
    """Parameters for the BM25-style sparse recipe."""
    model_config = ConfigDict(frozen=True)

    kind: Literal["sparse"] = "sparse"
    profile: VectorStrategyConfig = Field(discriminator="type")
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for ``profile`` (parallel-name pattern). "
            "Not user-overridable."
        ),
    )


class MultivectorParams(BaseModel):
    """Parameters for the late-interaction multivector recipe (ColBERT-style).
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["multivector"] = "multivector"
    profile: VectorStrategyConfig = Field(discriminator="type")
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for ``profile`` (parallel-name pattern). "
            "Not user-overridable."
        ),
    )
    max_appended_expansions: int = Field(default=2, ge=0)


class NativeHybridParams(BaseModel):
    """Parameters for the server-side hybrid recipe (Qdrant prefetch + fusion).
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["native_hybrid"] = "native_hybrid"
    profiles: List[VectorStrategyConfig] = Field(min_length=2)
    profile_names: List[str] = Field(
        ...,
        min_length=2,
        description=(
            "Catalog keys for ``profiles``, position-aligned with that "
            "list (parallel-name pattern). Length must equal "
            "``len(profiles)`` -- enforced by ``_lengths_match`` below. "
            "Set via ``named_profiles`` at catalog construction."
        ),
    )
    fusion: Literal["rrf", "dbsf"] = "rrf"

    @model_validator(mode="after")
    def _lengths_match(self) -> "NativeHybridParams":
        if len(self.profile_names) != len(self.profiles):
            raise ValueError(
                f"NativeHybridParams.profile_names length "
                f"({len(self.profile_names)}) must equal "
                f"NativeHybridParams.profiles length ({len(self.profiles)}). "
                f"The parallel-name pattern requires position alignment."
            )
        return self


class QuoteParams(BaseModel):
    """Parameters for the document-side HyDE / QuOTE-question recipe.
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["quote"] = "quote"
    profile: VectorStrategyConfig = Field(discriminator="type")
    profile_name: str = Field(
        ...,
        description=(
            "Catalog key for ``profile`` (parallel-name pattern). "
            "Not user-overridable."
        ),
    )
    top_n_multiplier: int = Field(default=10, ge=1)


class ConceptAnchoredGraphParams(BaseModel):
    """Parameters for the concept-anchored graph-walk recipe.
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["concept_anchored_graph"] = "concept_anchored_graph"
    walk_spec: WalkSpec


class HybridRRFParams(BaseModel):
    """Parameters for the app-side RRF composite over child recipes.
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["hybrid_rrf"] = "hybrid_rrf"
    children: List["RetrieverConfig"] = Field(min_length=2)
    k: int = Field(
        default=60,
        ge=1,
        description="Constant in the parent RRF formula 1/(k+rank).",
    )

    @model_validator(mode="after")
    def _forbid_nested_hybrids(self) -> "HybridRRFParams":
        for i, child in enumerate(self.children):
            if child.params.kind == "hybrid_rrf":
                raise ValueError(
                    f"HybridRRFParams.children[{i}] has kind='hybrid_rrf'; "
                    f"nested hybrids are not allowed."
                )
        return self

    @model_validator(mode="after")
    def _distinct_child_recipe_names(self) -> "HybridRRFParams":
        names = [c.recipe_name for c in self.children]
        if len(set(names)) != len(names):
            raise ValueError(
                f"HybridRRFParams.children must have distinct recipe_names "
                f"(arm identifiers must be unique); got {names!r}."
            )
        return self


RecipeParams = Annotated[
    Union[
        DenseParams,
        SparseParams,
        MultivectorParams,
        NativeHybridParams,
        QuoteParams,
        ConceptAnchoredGraphParams,
        HybridRRFParams,
    ],
    Field(discriminator="kind"),
]


# =============================================================================
# Stage configs
# =============================================================================


class RetrieverConfig(BaseModel):
    """A single retriever recipe resolved for one run.
    """
    model_config = ConfigDict(frozen=True)

    recipe_name: str
    top_n: int = Field(ge=1, description="First-stage retriever output count.")
    top_k: int = Field(ge=1, description="Final result count after rerank.")
    params: RecipeParams

    @model_validator(mode="after")
    def _top_n_ge_top_k(self) -> "RetrieverConfig":
        if self.top_n < self.top_k:
            raise ValueError(
                f"top_n ({self.top_n}) must be >= top_k ({self.top_k})."
            )
        return self


HybridRRFParams.model_rebuild()


class RerankerConfig(BaseModel):
    """Configuration for the cross-encoder reranker stage.
    """
    model_config = ConfigDict(frozen=True)

    reranker_profile: InProcessRerankerProfile


class PerCardMetricsConfig(BaseModel):
    """Per-card metrics configuration, travelling inside ``RetrievalConfig``."""
    model_config = ConfigDict(frozen=True)

    compute_judge_scores: bool = True
    judge_profile: Optional[InProcessRerankerProfile] = None
    compute_score_spread: bool = True
    schema_version: Literal["1"] = "1"


class CrossCardMetricsConfig(BaseModel):
    """Cross-card metrics configuration, passed standalone to ``compute_cross_metrics``."""
    model_config = ConfigDict(frozen=True)

    rbo_p: float = Field(
        default=0.9,
        gt=0.0,
        lt=1.0,
        description="Persistence parameter for Rank-Biased Overlap (Webber et al. 2010).",
    )
    schema_version: Literal["1"] = "1"


class SharedRetrievalConfig(BaseModel):
    """Run-scoped identifiers threaded alongside the retrieval stage config.
    """
    model_config = ConfigDict(frozen=True)

    cache_key: str


class RetrievalConfig(BaseModel):
    """Top-level parameter object for a single retrieve_* workflow.
    """
    model_config = ConfigDict(frozen=True)

    query_processing: QueryProcessingConfig = Field(default_factory=QueryProcessingConfig)
    retriever: RetrieverConfig
    reranker: Optional[RerankerConfig] = None
    per_card_metrics: PerCardMetricsConfig = Field(default_factory=PerCardMetricsConfig)
    shared: SharedRetrievalConfig
    schema_version: Literal["1"] = "1"