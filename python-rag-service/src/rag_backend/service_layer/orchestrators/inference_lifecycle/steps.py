"""Inference VRAM lifecycle steps.
"""
from typing import Set

from dbos import DBOS, DBOSConfiguredInstance  # type: ignore

from rag_backend.core.ports.inference import ModelLifecyclePort


@DBOS.dbos_class()
class InferenceLifecycleSteps(DBOSConfiguredInstance):

    def __init__(
        self,
        inference: ModelLifecyclePort,
        ner_cache_key: str,
    ) -> None:
        super().__init__("inference_lifecycle")
        self._inference = inference
        self._ner_cache_key = ner_cache_key

    @property
    def ner_cache_key(self) -> str:
        return self._ner_cache_key

    @DBOS.step(retries_allowed=True, max_attempts=1)
    async def release_models_not_in(self, keep: Set[str]) -> None:
        await self._inference.release_models_not_in(keep)