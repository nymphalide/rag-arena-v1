import logging
from typing import AsyncIterator, List, Optional
from ollama import AsyncClient  # type: ignore

from rag_backend.core.models.inference.profiles import (
    NetworkGenerationProfile,
    NetworkVectorProfile,
)
from rag_backend.providers.network.network_config import OllamaConfig


logger = logging.getLogger(__name__)


class OllamaAdapter:
    """
    Adapter Pattern for Ollama.
    Translates the system's agnostic prompt requests into Ollama's specific JSON structure.
    """

    def __init__(self, config: OllamaConfig) -> None:
        self.client = AsyncClient(host=config.host)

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
        # Mirror the Bedrock adapter: only include sampling knobs the
        # profile actually sets. Ollama tolerates receiving both, but
        # forwarding a value the catalog didn't declare misrepresents
        # the profile's intent (and drifts from the stricter Bedrock
        # adapter's behavior).
        options: dict = {}
        if profile.temperature is not None:
            options["temperature"] = profile.temperature
        if profile.top_p is not None:
            options["top_p"] = profile.top_p
        return {
            "model": profile.model,
            "format": profile.format,
            "options": options,
        }

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[dict]:
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        return messages