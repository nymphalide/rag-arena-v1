"""Curated catalog of generation profile bundles.
"""
from typing import Dict, List

from rag_backend.core.models.inference.profiles import (
    GenerationStrategyConfig,
    NetworkGenerationProfile,
)


class UnknownGeneratorError(ValueError):
    """Raised when a requested generator name is not in the catalog."""


NAMED_GENERATORS: Dict[str, GenerationStrategyConfig] = {
    "llama3_1_8b_ollama_deterministic": NetworkGenerationProfile(
        type="network_generation",
        provider="ollama",
        model="llama3.1:8b",
        temperature=0.0,
        top_p=0.9,
        max_concurrent_requests=2,
    ),
    "claude_haiku_4_5_bedrock_deterministic": NetworkGenerationProfile(
        type="network_generation",
        provider="bedrock",
        model="eu.anthropic.claude-haiku-4-5-20251001-v1:0",
        temperature=0.0,
        top_p=0.9,
        max_concurrent_requests=2,
    ),
}


def available_generators() -> List[str]:
    """The sorted list of generator names the catalog holds."""
    return sorted(NAMED_GENERATORS)


def load_generator(name: str) -> GenerationStrategyConfig:
    """Resolve a catalog generator name to its typed profile.
    """
    if name not in NAMED_GENERATORS:
        raise UnknownGeneratorError(
            f"Unknown generator {name!r}. "
            f"Available catalog generators: {available_generators()}. "
            f"To run a new generator, add it to "
            f"config/catalog/generators.py."
        )
    return NAMED_GENERATORS[name]