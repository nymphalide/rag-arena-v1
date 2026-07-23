"""Pydantic models for inference profile configurations.
"""
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

from rag_backend.core.models.inference.enums import VectorOutputKind


# =============================================================================
# Base contracts
# =============================================================================


class BaseInferenceProfile(BaseModel):
    """Properties shared by every inference model, regardless of execution boundary."""
    provider: str = Field(..., description="The vendor or engine identifier (e.g., 'ollama', 'fastembed')")
    model: str = Field(..., description="The exact model identifier required by the provider")


class BaseVectorProfile(BaseInferenceProfile):
    """Abstract base for embedding models.
    """
    output_kind: VectorOutputKind = Field(
        ...,
        description=(
            "The shape of vector this profile produces. Drives the "
            "Qdrant slot via VECTOR_FIELD_FOR_KIND (vectors.py)."
        ),
    )
    dimensions: Optional[int] = Field(
        default=None,
        description=(
            "The output vector size. Required for MULTIVECTOR and "
            "DENSE; ignored for SPARSE (sparse vectors are vocab-"
            "sized, not fixed-dim)."
        ),
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description=(
            "The model's effective input context window. Required "
            "for transformers profiles (late chunking's token-budget "
            "guard reads this); optional otherwise. See validators.py."
        ),
    )
    sparse_modifier: Optional[Literal["idf"]] = Field(
        default=None,
        description=(
            "Server-side score completion for sparse profiles. Set "
            "to 'idf' for BM25-emitting models (e.g. Qdrant/bm25) "
            "whose fastembed adapter writes only the TF side -- the "
            "Qdrant sparse field then completes the IDF factor at "
            "search time. Meaningful only for output_kind=SPARSE; "
            "participates in the cache key additively (exclude_none "
            "drops it for every profile that never sets it)."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> "BaseVectorProfile":
        if self.output_kind != VectorOutputKind.SPARSE and self.dimensions is None:
            raise ValueError(f"{self.output_kind.value!r} requires 'dimensions'")
        return self


class BaseGenerationProfile(BaseInferenceProfile):
    """Abstract base for text generation models."""
    temperature: Optional[float] = Field(
        default=None,
        description=(
            "Softmax temperature. None means the profile does not set "
            "this knob and the provider falls back to its model default. "
            "Some providers (e.g. Bedrock for Claude 4+) reject requests "
            "that specify both 'temperature' and 'top_p' -- profiles "
            "must pick one."
        ),
    )
    top_p: Optional[float] = Field(
        default=None,
        description=(
            "Nucleus sampling cutoff. None means the profile does not "
            "set this knob and the provider falls back to its model "
            "default. See the 'temperature' note above on providers "
            "that require mutual exclusion."
        ),
    )
    format: Optional[str] = Field(
        default=None,
        description=(
            "Enforces constrained decoding (e.g., 'json'). Requires "
            "parsing logic at the execution layer."
        ),
    )


# =============================================================================
# Concrete execution boundaries (the four corners of CORE-0002)
# =============================================================================


class NetworkVectorProfile(BaseVectorProfile):
    """Profile for embedding models reached over a network socket."""
    type: Literal["network_vector"] = "network_vector"
    max_concurrent_requests: int = Field(
        default=15,
        description="Network connection pool limit to prevent socket exhaustion",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional override for custom endpoint routing",
    )


class InProcessVectorProfile(BaseVectorProfile):
    """Profile for embedding models whose weights load into our process's RAM/VRAM."""
    type: Literal["in_process_vector"] = "in_process_vector"
    max_threads: int = Field(
        default=1,
        description="CPU thread limit (prevents OS-level thrashing on constrained hardware)",
    )
    device_override: Optional[str] = Field(
        default=None,
        description="Explicit target device ('cpu' or 'cuda')",
    )
    dtype: Literal["float32", "float16", "bfloat16"] = Field(
        default="float32",
        description=(
            "Numeric precision for weights and activations. The "
            "loader maps to torch.dtype and applies a CPU fallback: "
            "any non-float32 request on CPU silently downgrades to "
            "float32 (CPU + half-precision is broken in most PyTorch "
            "builds; downgrading rather than crashing matches the "
            "fastembed branch's CUDA-EP fallback). For long-context "
            "transformers profiles on Ampere+ GPUs, 'bfloat16' is "
            "the typical choice."
        ),
    )


class NetworkGenerationProfile(BaseGenerationProfile):
    """Profile for text-generation LLMs reached over a network socket."""
    type: Literal["network_generation"] = "network_generation"
    max_concurrent_requests: int = Field(
        default=2,
        description="Network connection pool limit to prevent socket exhaustion",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional override for custom endpoint routing",
    )


class InProcessGenerationProfile(BaseGenerationProfile):
    """Profile for text-generation LLMs whose weights load into our process's RAM/VRAM."""
    type: Literal["in_process_generation"] = "in_process_generation"
    max_threads: int = Field(
        default=1,
        description="CPU thread limit for fallback execution",
    )
    device_override: Optional[str] = Field(
        default=None,
        description="Explicit target device ('cpu' or 'cuda')",
    )


class InProcessRerankerProfile(BaseInferenceProfile):
    """Profile for cross-encoder reranker models loaded in-process.
    """
    type: Literal["in_process_reranker"] = "in_process_reranker"
    provider: str = Field(
        default="huggingface",
        description="ModelFactory dispatch key.",
    )
    device_override: Optional[str] = Field(
        default=None,
        description="Explicit target device ('cpu' or 'cuda').",
    )
    max_concurrent_calls: int = Field(
        default=1,
        ge=1,
        description="Gateway semaphore limit; one in flight by default.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Per-call batch fed to the cross-encoder's predict.",
    )
    max_tokens: int = Field(
        default=512,
        ge=1,
        description="Tokenizer truncation limit per (query, candidate) pair.",
    )


# =============================================================================
# Domain aliases -- the symbols call sites depend on
# =============================================================================

# Pydantic's "type" discriminator routes deserialisation. See CORE-0002.

VectorStrategyConfig = Union[NetworkVectorProfile, InProcessVectorProfile]
GenerationStrategyConfig = Union[NetworkGenerationProfile, InProcessGenerationProfile]