"""Curated catalog of retrieval-recipe configurations.
"""
from typing import Dict, List, Set

from rag_backend.config.catalog.profiles import named_profile, named_profiles
from rag_backend.core.models.retrieval_config import (
    ConceptAnchoredGraphParams,
    DenseParams,
    HybridRRFParams,
    MultivectorParams,
    NativeHybridParams,
    QuoteParams,
    RetrieverConfig,
    SparseParams,
)
from rag_backend.core.rag.walks.types import WalkSpec


class UnknownRecipeError(ValueError):
    """Raised when a requested recipe name is not in the catalog."""


NAMED_RECIPES: Dict[str, RetrieverConfig] = {}


# ---- Dense (single-vector cosine) -------------------------------------------

_profile, _profile_name = named_profile("late_chunking_bge_m3")
NAMED_RECIPES["dense_late_chunking_bge"] = RetrieverConfig(
    recipe_name="dense_late_chunking_bge",
    top_n=100, top_k=10,
    params=DenseParams(
        kind="dense",
        profile=_profile,
        profile_name=_profile_name,
    ),
)

_profile, _profile_name = named_profile("late_chunking_jina_v3")
NAMED_RECIPES["dense_late_chunking_jina_v3"] = RetrieverConfig(
    recipe_name="dense_late_chunking_jina_v3",
    top_n=100, top_k=10,
    params=DenseParams(
        kind="dense",
        profile=_profile,
        profile_name=_profile_name,
    ),
)

_profile, _profile_name = named_profile("generic_dense")
NAMED_RECIPES["dense_generic"] = RetrieverConfig(
    recipe_name="dense_generic",
    top_n=100, top_k=10,
    params=DenseParams(
        kind="dense",
        profile=_profile,
        profile_name=_profile_name,
    ),
)


# ---- Sparse (BM25 with server-side IDF completion) --------------------------

_profile, _profile_name = named_profile("bm25")
NAMED_RECIPES["sparse_bm25"] = RetrieverConfig(
    recipe_name="sparse_bm25",
    top_n=100, top_k=10,
    params=SparseParams(
        kind="sparse",
        profile=_profile,
        profile_name=_profile_name,
    ),
)


# ---- Multivector (ColBERT-style late interaction) ---------------------------

_profile, _profile_name = named_profile("colbert")
NAMED_RECIPES["multivector_colbert"] = RetrieverConfig(
    recipe_name="multivector_colbert",
    top_n=100, top_k=10,
    params=MultivectorParams(
        kind="multivector",
        profile=_profile,
        profile_name=_profile_name,
    ),
)


# ---- Native hybrid (Qdrant server-side fusion) ------------------------------

_profiles, _profile_names = named_profiles("late_chunking_bge_m3", "bm25")
NAMED_RECIPES["native_hybrid_rrf"] = RetrieverConfig(
    recipe_name="native_hybrid_rrf",
    top_n=100, top_k=10,
    params=NativeHybridParams(
        kind="native_hybrid",
        profiles=_profiles,
        profile_names=_profile_names,
        fusion="rrf",
    ),
)

_profiles, _profile_names = named_profiles("late_chunking_bge_m3", "bm25")
NAMED_RECIPES["native_hybrid_dbsf"] = RetrieverConfig(
    recipe_name="native_hybrid_dbsf",
    top_n=100, top_k=10,
    params=NativeHybridParams(
        kind="native_hybrid",
        profiles=_profiles,
        profile_names=_profile_names,
        fusion="dbsf",
    ),
)


_profile, _profile_name = named_profile("late_chunking_bge_m3")
NAMED_RECIPES["quote_dense_late_chunking_bge"] = RetrieverConfig(
    recipe_name="quote_dense_late_chunking_bge",
    top_n=100, top_k=10,
    params=QuoteParams(
        kind="quote",
        profile=_profile,
        profile_name=_profile_name,
    ),
)

_profile, _profile_name = named_profile("late_chunking_jina_v3")
NAMED_RECIPES["quote_dense_late_chunking_jina_v3"] = RetrieverConfig(
    recipe_name="quote_dense_late_chunking_jina_v3",
    top_n=100, top_k=10,
    params=QuoteParams(
        kind="quote",
        profile=_profile,
        profile_name=_profile_name,
    ),
)

_profile, _profile_name = named_profile("generic_dense")
NAMED_RECIPES["quote_dense_generic"] = RetrieverConfig(
    recipe_name="quote_dense_generic",
    top_n=100, top_k=10,
    params=QuoteParams(
        kind="quote",
        profile=_profile,
        profile_name=_profile_name,
    ),
)


# ---- Concept-anchored graph (seed -> walk -> spreading-activation rank) -----

NAMED_RECIPES["concept_anchored_graph_default"] = RetrieverConfig(
    recipe_name="concept_anchored_graph_default",
    top_n=100, top_k=10,
    params=ConceptAnchoredGraphParams(
        kind="concept_anchored_graph",
        walk_spec=WalkSpec(),
    ),
)


NAMED_RECIPES["hybrid_rrf_dense_content_and_quote"] = RetrieverConfig(
    recipe_name="hybrid_rrf_dense_content_and_quote",
    top_n=100, top_k=10,
    params=HybridRRFParams(
        kind="hybrid_rrf",
        children=[
            NAMED_RECIPES["dense_late_chunking_bge"],
            NAMED_RECIPES["quote_dense_late_chunking_bge"],
        ],
        k=60,
    ),
)

NAMED_RECIPES["hybrid_rrf_dense_and_graph"] = RetrieverConfig(
    recipe_name="hybrid_rrf_dense_and_graph",
    top_n=100, top_k=10,
    params=HybridRRFParams(
        kind="hybrid_rrf",
        children=[
            NAMED_RECIPES["dense_late_chunking_bge"],
            NAMED_RECIPES["concept_anchored_graph_default"],
        ],
        k=60,
    ),
)

NAMED_RECIPES["hybrid_rrf_dense_and_sparse"] = RetrieverConfig(
    recipe_name="hybrid_rrf_dense_and_sparse",
    top_n=100, top_k=10,
    params=HybridRRFParams(
        kind="hybrid_rrf",
        children=[
            NAMED_RECIPES["dense_late_chunking_bge"],
            NAMED_RECIPES["sparse_bm25"],
        ],
        k=60,
    ),
)

NAMED_RECIPES["hybrid_rrf_dense_quote_sparse"] = RetrieverConfig(
    recipe_name="hybrid_rrf_dense_quote_sparse",
    top_n=100, top_k=10,
    params=HybridRRFParams(
        kind="hybrid_rrf",
        children=[
            NAMED_RECIPES["dense_late_chunking_bge"],
            NAMED_RECIPES["quote_dense_late_chunking_bge"],
            NAMED_RECIPES["sparse_bm25"],
        ],
        k=60,
    ),
)


# Tidy up the loop-locals so they don't leak from the module namespace.
del _profile
del _profile_name
del _profiles
del _profile_names


# =============================================================================
# Catalog API
# =============================================================================


def available_recipes() -> List[str]:
    """The sorted list of recipe names the catalog holds."""
    return sorted(NAMED_RECIPES)


def load_recipe(name: str) -> RetrieverConfig:
    if name not in NAMED_RECIPES:
        raise UnknownRecipeError(
            f"Unknown recipe {name!r}. "
            f"Available catalog recipes: {available_recipes()}. "
            f"To run a new recipe, add it to "
            f"config/catalog/retrieval_recipes.py."
        )
    return NAMED_RECIPES[name]


# =============================================================================
# Recipe introspection -- the parallel-name pattern's consumer surface
# =============================================================================


def required_profile_names(recipe: RetrieverConfig) -> List[str]:
    p = recipe.params
    kind = p.kind
    if kind in ("dense", "sparse", "multivector", "quote"):
        return [p.profile_name]
    if kind == "native_hybrid":
        return sorted(set(p.profile_names))
    if kind == "concept_anchored_graph":
        return []
    if kind == "hybrid_rrf":
        names: Set[str] = set()
        for child in p.children:
            names.update(required_profile_names(child))
        return sorted(names)
    raise ValueError(
        f"required_profile_names: unhandled recipe kind {kind!r}. "
        f"Add a branch to this helper when extending RecipeParams."
    )