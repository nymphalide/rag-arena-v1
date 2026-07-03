# rag-tier: outer
import time
from typing import Optional, Tuple

from rag_backend.core.models.inference.profiles import GenerationStrategyConfig
from rag_backend.core.ports.inference import GenerationPort


class Generator:
    """Single-shot text generation engine.
    """

    def __init__(self, generation_port: GenerationPort) -> None:
        self._port = generation_port

    async def generate(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
        system_prompt: Optional[str] = None,
    ) -> Tuple[str, int]:
        t0 = time.monotonic()
        text = await self._port.generate(
            prompt=prompt,
            profile=profile,
            system_prompt=system_prompt,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)
        return text, latency_ms
