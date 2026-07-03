"""Cursor-paginated response envelope used by the inspection-side ports.
"""
from typing import Generic, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict


T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    """One page of cursor-paginated results.
    """
    model_config = ConfigDict(frozen=True)

    items: List[T]
    next_cursor: Optional[str] = None
    total: Optional[int] = None