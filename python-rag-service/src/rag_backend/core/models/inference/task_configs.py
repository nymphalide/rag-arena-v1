"""Task-stage configuration models -- QuOTE, NER, clustering.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

from rag_backend.core.models.inference.profiles import (
    GenerationStrategyConfig,
    NetworkGenerationProfile,
)
from rag_backend.core.models.inference.enums import (
    ClusteringAlgorithm,
    VectorOutputKind,
)


class QuOTEConfig(BaseModel):
    """Configuration for Question-Oriented Text Embedding synthesis."""
    llm: GenerationStrategyConfig = Field(
        discriminator="type",
        default_factory=lambda: NetworkGenerationProfile(
            type="network_generation",
            provider="ollama",
            model="llama3.1:8b",
            temperature=0.3,
            top_p=0.9,
            format="json",
            max_concurrent_requests=2,
        ),
    )
    question_count: int = 3
    prompt: str = (
        "You are a Romanian legal expert. Read the following traffic code text "
        "and generate exactly {count} hypothetical questions that a driver might ask, "
        "which are directly answered by this text. "
        "Respond ONLY in valid JSON format using the following schema: "
        '{{"questions": ["question 1", "question 2", "question 3"]}}\n\n'
        "Text: {content}"
    )


class NERProfile(BaseModel):
    """Configuration for zero-shot token classification (GLiNER today).

    `type` is a discriminator consistent with the vector-profile
    union convention (CORE-0002), so an extraction profile can be
    told apart structurally when serialised. `device_override`
    mirrors `InProcessVectorProfile`: profile-level device wins,
    else the process default supplied by the composition root
    (`providers/` never reads settings -- `LAW-6` [verify]).
    """
    type: Literal["in_process_extraction"] = "in_process_extraction"
    provider: str = "huggingface"
    model: str = "urchade/gliner_multi-v2.1"
    batch_size: int = 8
    max_concurrent_calls: int = 1
    device_override: Optional[str] = None


# Algorithm -> required input vector kind. Population-of-one today;
# Leiden would add a row here if added (LAW-11).
_EMBEDDING_KIND_FOR_ALGORITHM = {
    ClusteringAlgorithm.HDBSCAN: VectorOutputKind.DENSE,
}


class ClusteringProfile(BaseModel):
    """Hyperparameters for concept resolution / mathematical clustering."""
    algorithm: ClusteringAlgorithm = ClusteringAlgorithm.HDBSCAN
    min_cluster_size: int = 2
    min_samples: int = 1
    metric: str = "cosine"

    @property
    def required_embedding_kind(self) -> VectorOutputKind:
        """The vector-space kind this algorithm's input must be in."""
        return _EMBEDDING_KIND_FOR_ALGORITHM[self.algorithm]