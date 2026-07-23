"""Adapter for AWS Bedrock generation via the Converse / ConverseStream APIs."""
import asyncio
import logging
from contextlib import AsyncExitStack
from typing import AsyncIterator, List, Optional

import aioboto3  # type: ignore
from botocore.config import Config as BotoConfig # type: ignore
from botocore.exceptions import ClientError # type: ignore

from rag_backend.core.models.inference.profiles import (
    NetworkGenerationProfile,
    NetworkVectorProfile,
)
from rag_backend.providers.network.network_config import BedrockConfig


logger = logging.getLogger(__name__)


class BedrockAdapter:
    """
    Adapter Pattern for AWS Bedrock.
    Translates the system's agnostic prompt requests into Bedrock's Converse API calls.
    """

    def __init__(self, config: BedrockConfig) -> None:
        self._session = aioboto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            aws_session_token=config.session_token,
            region_name=config.region,
        )
        self._boto_config = BotoConfig(
            retries={"max_attempts": 4, "mode": "adaptive"},
            read_timeout=60,
            connect_timeout=10,
        )
        # aioboto3 >= 9 exposes clients as async context managers, so the
        # underlying client can only be created from inside a running loop.
        # We enter it lazily on first use and cache it under an AsyncExitStack
        # so close() can tear it down uniformly.
        self._client = None
        self._stack: Optional[AsyncExitStack] = None
        self._init_lock = asyncio.Lock()

    async def generate(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> str:
        client = await self._ensure_client()
        kwargs = self._build_converse_kwargs(prompt, profile, system_prompt)
        try:
            response = await client.converse(**kwargs)
            return response["output"]["message"]["content"][0]["text"]
        except ClientError as e:
            logger.error(f"[BedrockAdapter] Generation failed for model {profile.model}: {e}")
            raise

    async def generate_stream(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        client = await self._ensure_client()
        kwargs = self._build_converse_kwargs(prompt, profile, system_prompt)
        try:
            response = await client.converse_stream(**kwargs)
            async for event in response["stream"]:
                # Ignore non-content events: messageStart, messageStop,
                # metadata, and (importantly) reasoningContent / toolUse
                # deltas we do not currently consume.
                if "contentBlockDelta" not in event:
                    continue
                text = event["contentBlockDelta"]["delta"].get("text")
                if text:
                    yield text
        except ClientError as e:
            logger.error(f"[BedrockAdapter] Streaming generation failed for model {profile.model}: {e}")
            raise

    async def embed(self, text: str, profile: NetworkVectorProfile) -> Optional[List[float]]:
        """Bedrock is a generation-only provider in this build."""
        raise NotImplementedError(
            "Bedrock is a generation-only provider in this build. "
            "Use an in-process embedding profile (bge_m3, bm25) or an "
            "Ollama profile for network embeddings."
        )

    async def close(self) -> None:
        """Release the aioboto3 client. No-op if the adapter was never invoked."""
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._client = None
            logger.info("[BedrockAdapter] Network connections closed cleanly.")


    # ==========================================
    # PRIVATE HELPERS
    # ==========================================

    async def _ensure_client(self):
        """Lazy, concurrency-safe entry of the aioboto3 client."""
        # Fast path: already initialized, no lock needed.
        if self._client is not None:
            return self._client
        # Slow path: serialize concurrent first-callers on the init lock;
        # only one enters the context, the rest see the cached client.
        async with self._init_lock:
            if self._client is None:
                stack = AsyncExitStack()
                try:
                    client = await stack.enter_async_context(
                        self._session.client("bedrock-runtime", config=self._boto_config)
                    )
                    self._stack = stack
                    self._client = client
                except Exception:
                    await stack.aclose()
                    raise
        return self._client

    def _build_converse_kwargs(
        self,
        prompt: str,
        profile: NetworkGenerationProfile,
        system_prompt: Optional[str],
    ) -> dict:
        """Assemble the Converse-API kwargs from a NetworkGenerationProfile."""
        if profile.format is not None:
            raise ValueError(
                f"[BedrockAdapter] Bedrock catalog entries must not set 'format' "
                f"(received {profile.format!r} for model {profile.model!r}). "
                f"Bedrock's Converse API has no unified JSON-mode equivalent; "
                f"structured output requires per-model handling (Claude tool_use, "
                f"Nova additionalModelRequestFields) which is not implemented in "
                f"this build."
            )
        # Build inferenceConfig from only the knobs the profile sets.
        # Bedrock's Converse API rejects requests that specify both
        # 'temperature' and 'topP' for some models (notably Claude 4+),
        # so we never send a key the catalog left as None. If neither
        # is set, omit inferenceConfig entirely and let the model use
        # its provider-side defaults.
        inference_config: dict = {}
        if profile.temperature is not None:
            inference_config["temperature"] = profile.temperature
        if profile.top_p is not None:
            inference_config["topP"] = profile.top_p

        kwargs: dict = {
            "modelId": profile.model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
        }
        if inference_config:
            kwargs["inferenceConfig"] = inference_config
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]
        return kwargs