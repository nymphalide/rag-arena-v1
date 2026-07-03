"""Curated catalog of vector-strategy profile bundles.
"""
from typing import Dict, List, Tuple

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.inference.profiles import (
    InProcessVectorProfile,
    NetworkVectorProfile,
    VectorStrategyConfig,
)


class UnknownProfileError(ValueError):
    """Raised when a requested profile name is not in the catalog."""

NAMED_PROFILES: Dict[str, VectorStrategyConfig] = {
    "colbert": InProcessVectorProfile(
        type="in_process_vector",
        provider="fastembed",
        model="colbert-ir/colbertv2.0",
        output_kind=VectorOutputKind.MULTIVECTOR,
        dimensions=128,
        max_threads=1,
    ),
    "late_chunking_bge_m3": InProcessVectorProfile(
        type="in_process_vector",
        provider="transformers",
        model="BAAI/bge-m3",
        output_kind=VectorOutputKind.DENSE,
        dimensions=1024,
        max_tokens=8192,
        dtype="bfloat16",
        max_threads=1,
    ),
    "late_chunking_jina_v3": InProcessVectorProfile(
        type="in_process_vector",
        provider="transformers",
        model="jinaai/jina-embeddings-v3-hf",
        output_kind=VectorOutputKind.DENSE,
        dimensions=1024,
        max_tokens=8192,
        dtype="bfloat16",
        max_threads=1,
    ),
    "generic_dense": NetworkVectorProfile(
        type="network_vector",
        provider="ollama",
        model="nomic-embed-text",
        output_kind=VectorOutputKind.DENSE,
        dimensions=768,
        max_concurrent_requests=20,
    ),
    "bm25": InProcessVectorProfile(
        type="in_process_vector",
        provider="fastembed",
        model="Qdrant/bm25",
        output_kind=VectorOutputKind.SPARSE,
        # dimensions omitted: sparse vectors are vocab-sized, not fixed-dim.
        max_threads=1,
    ),
}


def available_profiles() -> List[str]:
    """The sorted list of profile names the catalog holds."""
    return sorted(NAMED_PROFILES)


def load_profiles(profile_names: List[str]) -> List[VectorStrategyConfig]:
    """Resolve catalog profile names to their typed bundles.
    """
    if not profile_names:
        raise UnknownProfileError(
            "No profiles requested. Name at least one catalog profile "
            f"(available: {available_profiles()})."
        )
    resolved: List[VectorStrategyConfig] = []
    for name in profile_names:
        if name not in NAMED_PROFILES:
            raise UnknownProfileError(
                f"Unknown profile '{name}'. "
                f"Available catalog profiles: {available_profiles()}. "
                f"To run a new profile, add it to "
                f"config/catalog/profiles.py."
            )
        resolved.append(NAMED_PROFILES[name])
    return resolved


# =============================================================================
# Parallel-name helpers for recipe-params construction
# =============================================================================


def named_profile(name: str) -> Tuple[VectorStrategyConfig, str]:
    if name not in NAMED_PROFILES:
        raise UnknownProfileError(
            f"Unknown profile '{name}'. "
            f"Available catalog profiles: {available_profiles()}."
        )
    return NAMED_PROFILES[name], name


def named_profiles(*names: str) -> Tuple[List[VectorStrategyConfig], List[str]]:
    if not names:
        raise UnknownProfileError(
            "No profiles requested. Name at least one catalog profile "
            f"(available: {available_profiles()})."
        )
    bundles: List[VectorStrategyConfig] = []
    for name in names:
        if name not in NAMED_PROFILES:
            raise UnknownProfileError(
                f"Unknown profile '{name}'. "
                f"Available catalog profiles: {available_profiles()}."
            )
        bundles.append(NAMED_PROFILES[name])
    return bundles, list(names)