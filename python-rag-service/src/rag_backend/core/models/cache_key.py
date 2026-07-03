"""Cache-key derivation for content-addressed Qdrant collections.
"""
import hashlib
import json
from typing import List, Optional

from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.task_configs import QuOTEConfig
from rag_backend.core.rag.walks.types import WalkSpec


def compute_cache_key(
    profiles: List[VectorStrategyConfig],
    quote_config: QuOTEConfig,
    version_hash: str,
    walk_spec: Optional[WalkSpec] = None,
) -> str:
    """Produce the 64-char SHA-256 cache key for a run configuration.
    """
    canonical = {
        "profiles": _canonical_profiles(profiles),
        "quote": _canonical_quote(quote_config),
        "version_hash": version_hash,
    }
    if walk_spec is not None:
        canonical["walk_spec"] = walk_spec.model_dump(mode="json", exclude_none=True)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_profiles(profiles: List[VectorStrategyConfig]) -> List[dict]:
    """Serialise profiles in deterministic order with stable JSON shape.
    """
    dumped = [p.model_dump(mode="json", exclude_none=True) for p in profiles]
    return sorted(dumped, key=lambda d: (d.get("output_kind", ""), d.get("model", "")))


def _canonical_quote(quote_config: QuOTEConfig) -> dict:
    """Serialise the QuOTE config (LLM profile + prompt + question_count)."""
    return quote_config.model_dump(mode="json", exclude_none=True)


def derive_collection_name(cache_key: str, prefix: str) -> str:
    """Compose a Qdrant collection name from a cache key and prefix.
    """
    return f"{prefix}__{cache_key[:12]}"