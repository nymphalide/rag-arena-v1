"""Configuration the network inference adapters require."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OllamaConfig:
    """Connection parameters for the Ollama HTTP server."""
    host: str


@dataclass(frozen=True)
class BedrockConfig:
    """AWS SigV4 credentials + region for the Bedrock runtime client.
    """
    region: str
    access_key_id: str
    secret_access_key: str
    session_token: Optional[str] = None


@dataclass(frozen=True)
class NetworkConfig:
    """Per-provider connection bundles for network inference adapters.
    """
    ollama: Optional[OllamaConfig] = None
    bedrock: Optional[BedrockConfig] = None