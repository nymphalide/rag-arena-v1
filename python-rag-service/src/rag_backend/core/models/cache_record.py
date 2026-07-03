"""Domain DTOs for the ingest cache-record row.
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ArmExclusion(BaseModel):
    model_config = ConfigDict(frozen=True)

    unit_id: str
    reason: str


class CacheRecordResponse(BaseModel):
    model_config = ConfigDict()

    cache_key: str
    collection_name: str
    corpus_version: str
    config_snapshot: Dict[str, Any]
    profile_names: List[str]
    status: RunStatus
    content_embedded_at: Optional[datetime] = None
    questions_generated_at: Optional[datetime] = None
    questions_embedded_at: Optional[datetime] = None
    unit_count: Optional[int] = None
    failed_repair_count: int = 0
    created_at: datetime
    last_used_at: datetime

    arm_exclusions: Dict[str, List[ArmExclusion]] = Field(default_factory=dict)