"""Cross-encoder reranker gateway under TensorEngine."""
import asyncio
import logging
from typing import Dict, Sequence

from rag_backend.core.models.inference.profiles import InProcessRerankerProfile
from rag_backend.providers.in_process.model_factory import ModelFactory
from rag_backend.providers.in_process.tensor_engine import TensorEngine

logger = logging.getLogger(__name__)


class RerankerGateway:
    """Cross-encoder reranker access point.
    """

    def __init__(
        self,
        tensor_engine: TensorEngine,
        model_factory: ModelFactory,
    ) -> None:
        self._tensor_engine = tensor_engine
        self._model_factory = model_factory
        self._semaphores: Dict[str, asyncio.Semaphore] = {}

    def _get_semaphore(self, cache_key: str, limit: int) -> asyncio.Semaphore:
        """Dynamic per-cache_key semaphore; one in flight by default."""
        if cache_key not in self._semaphores:
            self._semaphores[cache_key] = asyncio.Semaphore(limit)
        return self._semaphores[cache_key]

    async def rerank(
        self,
        query: str,
        candidates: Sequence[str],
        profile: InProcessRerankerProfile,
    ) -> Sequence[float]:
        """Score each (query, candidate) pair; return scores in input order.
        """
        if not candidates:
            return []

        cache_key, loader = self._model_factory.build_reranking(profile)
        model = await self._tensor_engine.get_model(cache_key, loader)
        sem = self._get_semaphore(cache_key, profile.max_concurrent_calls)
        pairs = [[query, c] for c in candidates]

        def _sync_predict():
            return model.predict(
                pairs,
                batch_size=profile.batch_size,
                show_progress_bar=False,
            ).tolist()

        async with sem:
            return await asyncio.to_thread(_sync_predict)