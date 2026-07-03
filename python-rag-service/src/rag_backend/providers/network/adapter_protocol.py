from typing import AsyncIterator, List, Optional, Protocol

from rag_backend.core.models.inference.profiles import NetworkGenerationProfile, NetworkVectorProfile


class LLMAdapterProtocol(Protocol):
    """
    Duck-typing protocol (Structural Subtyping) for all LLM providers.
    Any new adapter (OpenAI, Anthropic, vLLM) must implement these exact signatures
    to be dynamically routed by the Dispatcher.
    """

    async def generate(
            self,
            prompt: str,
            profile: NetworkGenerationProfile,
            system_prompt: Optional[str] = None,
    ) -> str:
        """Translates a standard prompt into vendor-specific API calls."""
        ...

    def generate_stream(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Translates a streaming prompt into vendor-specific API calls."""
        ...


    async def embed(self, text: str, profile: NetworkVectorProfile) -> Optional[List[float]]:
        """Translates an embedding request into vendor-specific API calls."""
        ...

    async def close(self) -> None:
        """Closes any underlying network client sessions."""
        ...