"""Inference facade.
"""
import logging
from typing import AsyncIterator, List, Optional, Sequence, Set, Tuple

from typing_extensions import assert_never  # 3.10 backport; remove on 3.11+

from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.inference.profiles import (
    GenerationStrategyConfig,
    InProcessGenerationProfile,
    InProcessRerankerProfile,
    InProcessVectorProfile,
    NetworkGenerationProfile,
    NetworkVectorProfile,
    VectorStrategyConfig,
)
from rag_backend.core.ports.inference import (
    EmbeddingPort,
    ExtractionPort,
    GenerationPort,
    RerankerPort,
    SpanEmbeddingPort,
)
from rag_backend.providers.in_process.in_process_gateway import InProcessGateway
from rag_backend.providers.in_process.ner_gateway import NerGateway
from rag_backend.providers.in_process.reranker_gateway import RerankerGateway
from rag_backend.providers.network.provider_gateway import ProviderGateway

logger = logging.getLogger(__name__)


class InferenceService(
    EmbeddingPort, GenerationPort, SpanEmbeddingPort, ExtractionPort, RerankerPort
):
    """Facade over the inference subsystem.
    """

    def __init__(
        self,
        provider_gateway: ProviderGateway,
        in_process_gateway: InProcessGateway,
        ner_gateway: NerGateway,
        reranker_gateway: RerankerGateway,
    ) -> None:
        self._provider_gateway = provider_gateway
        self._in_process_gateway = in_process_gateway
        self._ner_gateway = ner_gateway
        self._reranker_gateway = reranker_gateway

    # ─── EmbeddingPort ────────────────────────────────────────────

    async def embed(
        self,
        texts: List[str],
        profile: VectorStrategyConfig,
        mode: EmbeddingMode,
    ) -> List:
        match profile:
            case NetworkVectorProfile():
                gateway = self._provider_gateway
            case InProcessVectorProfile():
                gateway = self._in_process_gateway
            case _:
                assert_never(profile)
        return await gateway.embed(texts=texts, profile=profile, mode=mode)

    # ─── GenerationPort ───────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
        system_prompt: Optional[str] = None,
    ) -> str:
        match profile:
            case NetworkGenerationProfile():
                gateway = self._provider_gateway
            case InProcessGenerationProfile():
                gateway = self._in_process_gateway
            case _:
                assert_never(profile)
        return await gateway.generate(
            prompt=prompt, profile=profile, system_prompt=system_prompt
        )

    async def generate_stream(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        match profile:
            case NetworkGenerationProfile():
                gateway = self._provider_gateway
            case InProcessGenerationProfile():
                gateway = self._in_process_gateway
            case _:
                assert_never(profile)
        async for chunk in gateway.generate_stream(
            prompt=prompt, profile=profile, system_prompt=system_prompt
        ):
            yield chunk

    # ─── ExtractionPort ───────────────────────────────────────────

    async def extract(
        self,
        texts: List[str],
        labels: List[str],
    ) -> List[List[dict]]:
        return await self._ner_gateway.extract(texts=texts, labels=labels)


    async def embed_with_spans(
        self,
        text: str,
        char_spans: List[Tuple[int, int]],
        profile: VectorStrategyConfig,
    ) -> List[List[float]]:
        match profile:
            case InProcessVectorProfile():
                return await self._in_process_gateway.embed_with_spans(
                    text=text, char_spans=char_spans, profile=profile,
                )
            case NetworkVectorProfile():
                raise NotImplementedError(
                    f"embed_with_spans is not supported on network "
                    f"profiles; got {profile.model!r}. Use a "
                    "transformers profile for late chunking."
                )
            case _:
                assert_never(profile)

    async def count_tokens(self, text: str, profile: VectorStrategyConfig) -> int:
        match profile:
            case InProcessVectorProfile():
                return await self._in_process_gateway.count_tokens(
                    text=text, profile=profile,
                )
            case NetworkVectorProfile():
                raise NotImplementedError(
                    f"count_tokens is not supported on network profiles; "
                    f"got {profile.model!r}. Use a transformers profile."
                )
            case _:
                assert_never(profile)

    # ─── RerankerPort ─────────────────────────────────────────────

    async def rerank(
        self,
        query: str,
        candidates: Sequence[str],
        profile: InProcessRerankerProfile,
    ) -> Sequence[float]:
        match profile:
            case InProcessRerankerProfile():
                return await self._reranker_gateway.rerank(
                    query=query, candidates=candidates, profile=profile,
                )
            case _:
                assert_never(profile)


    async def release_models_not_in(self, keep: Set[str]) -> None:
        resident = self._in_process_gateway.tensor_engine.loaded_keys()
        for key in resident - keep:
            await self._in_process_gateway.tensor_engine.evict_model(key)