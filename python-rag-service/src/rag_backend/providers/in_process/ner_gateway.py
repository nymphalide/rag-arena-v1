import asyncio
import logging
from typing import List

from rag_backend.core.models.inference.task_configs import NERProfile
from rag_backend.providers.in_process.model_factory import ModelFactory
from rag_backend.providers.in_process.tensor_engine import TensorEngine

logger = logging.getLogger(__name__)


class NerGateway:

    def __init__(
        self,
        tensor_engine: TensorEngine,
        model_factory: ModelFactory,
        ner_profile: NERProfile,
    ) -> None:
        self._tensor_engine = tensor_engine
        self._batch_size = ner_profile.batch_size
        # Build the (cache_key, loader) once; the loader stays unused
        # until the first extract() actually needs the weights resident.
        self._cache_key, self._loader = model_factory.build_extraction(ner_profile)
        self._inference_semaphore = asyncio.Semaphore(
            ner_profile.max_concurrent_calls
        )

    @property
    def cache_key(self) -> str:
        return self._cache_key

    async def extract(
        self, texts: List[str], labels: List[str]
    ) -> List[List[dict]]:
        if not texts:
            return []

        model = await self._tensor_engine.get_model(self._cache_key, self._loader)

        def _sync_predict() -> List[List[dict]]:
            return model.batch_predict_entities(
                texts, labels, batch_size=self._batch_size
            )

        async with self._inference_semaphore:
            return await asyncio.to_thread(_sync_predict)