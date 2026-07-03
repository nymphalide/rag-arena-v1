import logging
from typing import AsyncIterator, List, Optional
from ollama import AsyncClient  # type: ignore

from rag_backend.core.models.inference.profiles import (
    NetworkGenerationProfile,
    NetworkVectorProfile,
)
from rag_backend.providers.network.network_config import NetworkConfig


logger = logging.getLogger(__name__)


class OllamaAdapter:
    """
    Adapter Pattern for Ollama.
    Translates the system's agnostic prompt requests into Ollama's specific JSON structure.
    """

    def __init__(self, network_config: NetworkConfig) -> None:
        self.client = AsyncClient(host=network_config.ollama_host)

    async def generate(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> str:
        # Build the request config and message list using the shared helpers
        # so generate() and generate_stream() stay in lockstep.
        config = self._build_config(profile)
        messages = self._build_messages(prompt, system_prompt)

        try:
            response = await self.client.chat(messages=messages, **config)
            return response['message']['content']
        except Exception as e:
            logger.error(f"[OllamaAdapter] Generation failed for model {profile.model}: {e}")
            raise

    async def generate_stream(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        config = self._build_config(profile)
        messages = self._build_messages(prompt, system_prompt)

        try:
            async for partial in await self.client.chat(messages=messages, stream=True, **config):
                chunk = partial.get('message', {}).get('content', '')
                if chunk:
                    yield chunk
        except Exception as e:
            logger.error(f"[OllamaAdapter] Streaming generation failed for model {profile.model}: {e}")
            raise

    async def embed(self, text: str, profile: NetworkVectorProfile) -> Optional[List[float]]:
        if not text.strip():
            return None

        try:
            response = await self.client.embeddings(model=profile.model, prompt=text)
            return response['embedding']
        except Exception as e:
            logger.error(f"[OllamaAdapter] Embedding failed for model {profile.model}: {e}")
            raise

    async def close(self) -> None:
        """Gracefully shuts down the httpx client under the hood."""
        # The Ollama python client wraps httpx.AsyncClient. We explicitly close it here.
        if hasattr(self.client, '_client'):
            await self.client._client.aclose()
            logger.info("[OllamaAdapter] Network connections closed cleanly.")



    # ==========================================
    # PRIVATE BUILDERS
    # ==========================================

    @staticmethod
    def _build_config(profile: NetworkGenerationProfile) -> dict:
        return {
            "model": profile.model,
            "format": profile.format,
            "options": {
                "temperature": profile.temperature,
                "top_p": profile.top_p,
            }
        }

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[dict]:
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        return messages