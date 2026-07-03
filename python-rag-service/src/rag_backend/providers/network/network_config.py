"""Configuration the network inference adapters require.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkConfig:
    """Connection parameters for network inference vendors."""
    ollama_host: str
    # future vendors land here: openai_api_key, anthropic_api_key, ...