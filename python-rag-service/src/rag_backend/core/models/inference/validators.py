"""Domain validators for inference profiles.
"""
from typing import Dict, List

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.inference.profiles import VectorStrategyConfig


_KNOWN_MODEL_DIMENSIONS = {
    "BAAI/bge-m3": 1024,
    "intfloat/multilingual-e5-large": 1024,
    "jinaai/jina-embeddings-v3": 1024,
    "nomic-embed-text": 768,
    "colbert-ir/colbertv2.0": 128,
}


def validate_profile_dimensions(profile: VectorStrategyConfig) -> None:
    expected = _KNOWN_MODEL_DIMENSIONS.get(profile.model)
    if expected is None:
        return
    if profile.dimensions != expected:
        raise ValueError(
            f"Profile for model {profile.model!r} declares "
            f"dimensions={profile.dimensions} but the verified output "
            f"size is {expected}. Either correct the dimensions field "
            f"or remove the model from the verified-dimensions table."
        )


def validate_graph_embedding_profile(profile: VectorStrategyConfig) -> None:
    if profile.output_kind is not VectorOutputKind.DENSE:
        raise ValueError(
            f"Graph embedding profile must be DENSE; got "
            f"{profile.output_kind.value!r} for model {profile.model!r}."
        )


def validate_at_most_one_profile_per_output_kind(
    profiles: List[VectorStrategyConfig],
) -> None:
    by_kind: Dict[VectorOutputKind, List[str]] = {}
    for p in profiles:
        by_kind.setdefault(p.output_kind, []).append(p.model)
    collisions = {k: v for k, v in by_kind.items() if len(v) > 1}
    if collisions:
        details = "; ".join(
            f"{kind.value}: {models}" for kind, models in collisions.items()
        )
        raise ValueError(
            f"Profile list violates one-profile-per-output_kind: {details}. "
            f"Each output_kind has a single slot on NamedVectors."
        )


def validate_transformers_profile_max_tokens(profile: VectorStrategyConfig) -> None:
    if profile.provider != "transformers":
        return
    if profile.max_tokens is None:
        raise ValueError(
            f"Transformers profile for model {profile.model!r} must "
            f"declare 'max_tokens' (the model's input context window). "
            f"Late chunking reads it for the token-budget guard."
        )


def validate_profile(profile: VectorStrategyConfig) -> None:
    validate_profile_dimensions(profile)
    validate_transformers_profile_max_tokens(profile)