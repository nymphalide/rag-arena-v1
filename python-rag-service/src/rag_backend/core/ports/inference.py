"""Role ports for the inference subsystem.
"""
from typing import AsyncIterator, List, Optional, Protocol, Sequence, Set, Tuple

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.inference.profiles import (
    GenerationStrategyConfig,
    InProcessRerankerProfile,
    VectorStrategyConfig,
)


class EmbeddingPort(Protocol):

    async def embed(
        self,
        texts: List[str],
        profile: VectorStrategyConfig,
        mode: EmbeddingMode,
    ) -> List: ...


class GenerationPort(Protocol):
    """Produces text completions, single-shot or streaming."""

    async def generate(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
        system_prompt: Optional[str] = None,
    ) -> str: ...

    def generate_stream(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]: ...


class SpanEmbeddingPort(Protocol):

    async def embed_with_spans(
        self,
        text: str,
        char_spans: List[Tuple[int, int]],
        profile: VectorStrategyConfig,
    ) -> List[List[float]]: ...

    async def count_tokens(self, text: str, profile: VectorStrategyConfig) -> int: ...


class ExtractionPort(Protocol):
    """Zero-shot extraction (NER) over batches of text."""

    async def extract(
        self,
        texts: List[str],
        labels: List[str],
    ) -> List[List[dict]]: ...


class RerankerPort(Protocol):
    """Produces per-pair relevance scores for a query against candidates.
    """

    async def rerank(
        self,
        query: str,
        candidates: Sequence[str],
        profile: InProcessRerankerProfile,
    ) -> Sequence[float]: ...


class ModelLifecyclePort(Protocol):
    """VRAM lifecycle control over the in-process model pool.

    Releases every loaded model whose cache key is not in ``keep``.
    """

    async def release_models_not_in(self, keep: Set[str]) -> None: ...