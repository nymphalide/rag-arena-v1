"""Run-scoped typed configuration objects.
"""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.task_configs import (
    ClusteringProfile,
    NERProfile,
    QuOTEConfig,
)
from rag_backend.core.rag.walks.types import WalkSpec


class LawunitConfig(BaseModel):
    """Lawunit-stage configuration."""

    model_config = ConfigDict(frozen=True)

    batch_size: int = 50


class VectorConfig(BaseModel):
    """Vector-stage configuration.
    """

    model_config = ConfigDict(frozen=True)

    profiles: List[VectorStrategyConfig]
    profile_names: List[str]
    quote_config: QuOTEConfig
    batch_size: int = 50
    force: bool = False
    regenerate_questions: bool = True
    embed_content_arm: bool = True
    embed_questions_arm: bool = True
    walk_spec: Optional[WalkSpec] = None


class GraphConfig(BaseModel):
    """Graph-stage configuration.
    """

    model_config = ConfigDict(frozen=True)

    embedding_profile: VectorStrategyConfig
    embedding_profile_name: Optional[str] = None
    clustering_profile: ClusteringProfile = Field(default_factory=ClusteringProfile)
    ner_profile: NERProfile = Field(default_factory=NERProfile)


class SharedConfig(BaseModel):
    """Run-scoped identifiers threaded alongside every stage config.
    """

    model_config = ConfigDict(frozen=True)

    version_hash: Optional[str] = None
    cache_key: Optional[str] = None


class RunConfig(BaseModel):

    model_config = ConfigDict(frozen=True)

    lawunit: LawunitConfig = Field(default_factory=LawunitConfig)
    vector: VectorConfig
    graph: GraphConfig
    shared: SharedConfig = Field(default_factory=SharedConfig)