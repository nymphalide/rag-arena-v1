"""JSON (de)serialisation at the generation producer/consumer boundary.
"""
from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def encode_config(model: BaseModel) -> Dict[str, Any]:
    return model.model_dump(mode="json", exclude_none=True)


def decode_config(model_cls: Type[M], payload: Dict[str, Any]) -> M:
    return model_cls.model_validate(payload)