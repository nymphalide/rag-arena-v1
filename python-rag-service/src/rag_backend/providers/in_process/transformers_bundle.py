"""Bundled artifact returned by the transformers loader.
"""
from dataclasses import dataclass
from typing import Any, Callable, Literal


@dataclass(frozen=True)
class TransformersBundle:
    """Loaded transformers model + tokenizer + per-call encoder closure.
    """

    model: Any
    tokenizer: Any
    encode: Callable[..., Any]
    device: str
    query_pooling: Literal["cls", "mean"]