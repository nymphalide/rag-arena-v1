import importlib
import logging
import asyncio
from typing import AsyncIterator, Dict, List, Optional

from rag_backend.providers.network.network_config import NetworkConfig
from rag_backend.core.models.inference.profiles import NetworkGenerationProfile, NetworkVectorProfile
from rag_backend.core.models.inference.enums import EmbeddingMode, InProcessProvider, NetworkProvider

from rag_backend.providers.network.adapter_protocol import LLMAdapterProtocol
from rag_backend.providers.network import adapters

logger = logging.getLogger(__name__)


class ProviderGateway:
    """
    Infrastructure gateway for network-bound inference APIs (Generation & 1D Embeddings).

    Responsibilities:
    1. Architectural Enforcement: Blocks local tensor models from entering the API flow.
    2. Plugin Discovery: Lazy-loads specific vendor adapters dynamically at runtime.
    3. Concurrency Throttling: Enforces semaphore limits dynamically per-model/provider.
    4. Lifecycle Management: Closes open adapter sockets via shutdown().

    Lifecycle is owned by the DI container, which registers a single instance
    per process. Uniqueness is a property of the registration, not of the class.
    """

    # MAINTAINER NOTES:
    # To add new providers (e.g., Anthropic, vLLM), drop a `{provider}_adapter.py`
    # file into the `adapters` directory. The Plugin Discovery engine will find
    # and initialize it at runtime without requiring modifications to this file.

    def __init__(self, network_config: NetworkConfig):
        self._network_config = network_config
        self._adapters: Dict[str, LLMAdapterProtocol] = {}
        self._semaphores: Dict[str, asyncio.Semaphore] = {}

    def _get_adapter(self, provider: str) -> LLMAdapterProtocol:
        """
        Plugin Pattern (Dynamic Auto-Discovery).
        Lazy-loads adapters dynamically based on the provider string.

        Args:
            provider (str): The vendor name (e.g., 'ollama', 'openai').

        Returns:
            LLMAdapterProtocol: The initialized vendor adapter.

        Raises:
            ValueError: If the file or class naming convention is violated.
        """
        provider_lower = provider.lower()

        # 1. The Blacklist Check: Block complex local tensor routing
        in_process_providers = [p.value for p in InProcessProvider]
        if provider_lower in in_process_providers:
            raise ValueError(
                f"Architectural Violation: '{provider}' is a local tensor engine. "
                "Bypass ProviderGateway and interact directly with TensorEngine."
            )

        # 2. The Whitelist Check: Ensure we only load recognized APIs
        network_providers = [p.value for p in NetworkProvider]
        if provider_lower not in network_providers:
            raise ValueError(
                f"Unsupported Provider: '{provider}'. "
                f"Supported commodity APIs are: {network_providers}"
            )

        # 3. Dynamic Plugin Loading
        if provider_lower not in self._adapters:
            # We construct the expected file and class names based on the provider string.
            # e.g., provider "ollama" expects file "ollama_adapter.py" and class "OllamaAdapter".
            package_path = adapters.__name__
            module_name = f"{package_path}.{provider_lower}_adapter"
            class_name = f"{provider_lower.capitalize()}Adapter"

            try:
                # Dynamically import the module
                module = importlib.import_module(module_name)
                # Extract the class from the module
                adapter_class = getattr(module, class_name)

                # Sub-config lookup: each adapter receives only its own sub-config.
                # Naming convention: provider="ollama" -> network_config.ollama.
                provider_config = getattr(self._network_config, provider_lower, None)
                if provider_config is None:
                    raise ValueError(
                        f"Provider {provider!r} adapter requested but no "
                        f"{class_name.replace('Adapter', 'Config')} was provided "
                        f"in NetworkConfig. Check settings.py and deployment secrets."
                    )

                # Instantiate the adapter and cache it for future calls
                self._adapters[provider_lower] = adapter_class(provider_config)
                logger.info(f"Dynamically loaded Provider adapter: {class_name}")

            except ImportError:
                raise ValueError(f"Adapter file not found for provider '{provider}'. Expected: {module_name}.py")
            except AttributeError:
                raise ValueError(f"Adapter class '{class_name}' not found inside {module_name}.py")

        return self._adapters[provider_lower]

    def _get_semaphore(self, lock_key: str, max_concurrent: int) -> asyncio.Semaphore:
        """
        Dynamic Semaphore Pattern.
        Creates and caches an isolated asyncio.Semaphore for a distinct provider/model combination.

        Args:
            lock_key (str): Unique identifier (e.g., 'gen:openai:gpt-4o').
            max_concurrent (int): The hardware/network limit pulled from the configuration.

        Returns:
            asyncio.Semaphore: The concurrency lock.
        """
        if lock_key not in self._semaphores:
            self._semaphores[lock_key] = asyncio.Semaphore(max_concurrent)
        return self._semaphores[lock_key]

    async def generate(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Routes a text generation request to the appropriate adapter under a strict concurrency lock.

        Args:
            prompt (str): The primary user/system query.
            profile (NetworkGenerationProfile): The exact configuration profile driving this request.
            system_prompt (Optional[str]): Optional system context.

        Returns:
            str: The generated text response.
        """
        adapter = self._get_adapter(profile.provider)

        # Create a unique lock key based on the provider and model
        lock_key = f"gen:{profile.provider}:{profile.model}"
        semaphore = self._get_semaphore(lock_key, profile.max_concurrent_requests)

        # Acquire the lock before executing the network call
        async with semaphore:
            return await adapter.generate(prompt, profile, system_prompt)

    async def generate_stream(
            self,
            prompt: str,
            profile: NetworkGenerationProfile,
            system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """
        Routes a streaming text generation request to the appropriate adapter
        under a strict concurrency lock.

        Args:
            prompt (str): The primary user/system query.
            profile (NetworkGenerationProfile): The exact configuration profile driving this request.
            system_prompt (Optional[str]): Optional system context.

        Yields:
            str: Text chunks as the provider produces them.
        """
        adapter = self._get_adapter(profile.provider)

        # Lock key intentionally shared with generate() — streaming and non-streaming
        # requests against the same model compete for the same connection budget.
        # Splitting them would let streaming requests bypass the non-streaming limit.
        lock_key = f"gen:{profile.provider}:{profile.model}"
        semaphore = self._get_semaphore(lock_key, profile.max_concurrent_requests)

        # The semaphore is held for the entire iteration. Python's async generator
        # cleanup (aclose, exception unwinding) ensures release on any exit path.
        async with semaphore:
            async for chunk in adapter.generate_stream(prompt, profile, system_prompt):
                yield chunk

    async def embed(self, texts: List[str], profile: NetworkVectorProfile, mode: EmbeddingMode) -> List:
        """
        Routes a batch vector embedding request to the appropriate adapter under a strict concurrency lock.

        Args:
            texts (List[str]): The batch of texts to embed.
            profile (NetworkVectorProfile): The exact configuration profile driving this request.
            mode (EmbeddingMode): Required by the port contract (SL-0001).
                Network embedding APIs (Ollama, OpenAI) treat documents
                and queries symmetrically, so this is dropped here --
                the flag exists for asymmetric in-process models.

        Returns:
            List: A list of dense vector representations corresponding to the input texts.
                  Empty texts within the batch may return None.
        """
        # mode is intentionally unused: network endpoints are one-per-model and symmetric.
        del mode

        adapter = self._get_adapter(profile.provider)
        lock_key = f"emb:{profile.provider}:{profile.model}"
        semaphore = self._get_semaphore(lock_key, profile.max_concurrent_requests)

        async def _embed_one(text: str):
            async with semaphore:
                return await adapter.embed(text, profile)

        return await asyncio.gather(*(_embed_one(t) for t in texts))

    async def shutdown(self) -> None:
        """
        Graceful Lifecycle Management.
        Triggers the close() method on all loaded plugins.
        """
        for name, adapter in self._adapters.items():
            try:
                await adapter.close()
                logger.info(f"Successfully closed adapter connections for: {name}")
            except Exception as e:
                logger.error(f"Failed to close adapter connections for {name}: {e}")