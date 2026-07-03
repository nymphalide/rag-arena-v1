from typing import Any, Dict, List, Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import ENUM, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from rag_backend.core.models.unit_type import UnitType
from rag_backend.core.models.cache_record import RunStatus
from rag_backend.persistence.relational.session import Base

class LawUnit(Base):
    __tablename__ = "law_units"

    # --- Primary Keys & Identifiers ---
    id: Mapped[str] = mapped_column(String, primary_key=True, index=True)

    # --- Hierarchy & Graph Relationships ---
    parent_id: Mapped[Optional[str]] = mapped_column(
        String,
        ForeignKey("law_units.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    # --- Content ---
    content: Mapped[str] = mapped_column(Text, nullable=False)

    unit_type: Mapped[UnitType] = mapped_column(
        ENUM(UnitType, name="unit_type_enum", create_type=True, metadata=Base.metadata),
        nullable=False,
    )

    # --- Metadata ---
    # Stores flexible data like {"chapter_title": "...", "breadcrumbs": [...]}
    meta_info: Mapped[Dict[str, Any]] = mapped_column("meta_info", JSONB, server_default="{}")

    children: Mapped[List["LawUnit"]] = relationship(
        "LawUnit",
        back_populates="parent",
        foreign_keys=[parent_id],
        cascade="all, delete-orphan",
        lazy="raise",
    )

    parent: Mapped[Optional["LawUnit"]] = relationship(
        "LawUnit",
        remote_side=[id],
        foreign_keys=[parent_id],
        back_populates="children",
        lazy="raise",
    )

    hypothetical_questions: Mapped[List["HypotheticalQuestion"]] = relationship(
        "HypotheticalQuestion",
        back_populates="law_unit",
        cascade="all, delete-orphan",
        lazy="raise",
    )

    def __repr__(self) -> str:
        return f"<LawUnit(id='{self.id}', type='{self.unit_type}', parent='{self.parent_id}')>"


class HypotheticalQuestion(Base):
    __tablename__ = "hypothetical_questions"

    __table_args__ = (
        UniqueConstraint("law_unit_id", "text_hash", name="uix_law_unit_text_hash"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    law_unit_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("law_units.id", ondelete="CASCADE"),
        index=True,
    )

    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    generation_model: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    law_unit: Mapped["LawUnit"] = relationship(
        "LawUnit",
        back_populates="hypothetical_questions",
        lazy="raise",
    )


class IngestCacheRecord(Base):
    __tablename__ = "ingest_cache_records"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    corpus_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Snapshot of the inputs that produced cache_key. Stored for human-
    # readable provenance; not used in the cache check itself.
    config_snapshot: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)

    profile_names: Mapped[List[str]] = mapped_column(JSONB, nullable=False)

    status: Mapped[RunStatus] = mapped_column(
        ENUM(RunStatus, name="run_status_enum", create_type=True, metadata=Base.metadata),
        nullable=False,
    )

    content_embedded_at: Mapped[Optional[DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    questions_generated_at: Mapped[Optional[DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    questions_embedded_at: Mapped[Optional[DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    unit_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    failed_repair_count: Mapped[int] = mapped_column(Integer, server_default="0", default=0, nullable=False)

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    last_used_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    arm_exclusions: Mapped[List["IngestCacheRecordArmExclusion"]] = relationship(
        "IngestCacheRecordArmExclusion",
        cascade="all, delete-orphan",
        lazy="selectin",
        back_populates="record",
    )

    def __repr__(self) -> str:
        return (
            f"<IngestCacheRecord(cache_key='{self.cache_key[:12]}...', "
            f"collection='{self.collection_name}', status='{self.status}')>"
        )


class IngestCacheRecordArmExclusion(Base):

    __tablename__ = "cache_record_arm_exclusions"

    cache_key: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("ingest_cache_records.cache_key", ondelete="CASCADE"),
        primary_key=True,
    )
    arm: Mapped[str] = mapped_column(String(64), primary_key=True)
    unit_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    reason: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    record: Mapped["IngestCacheRecord"] = relationship(
        "IngestCacheRecord",
        back_populates="arm_exclusions",
        lazy="raise",
    )

    def __repr__(self) -> str:
        return (
            f"<IngestCacheRecordArmExclusion("
            f"cache_key='{self.cache_key[:12]}...', arm='{self.arm}', "
            f"unit_id='{self.unit_id}', reason='{self.reason}')>"
        )


class QueryTargetLabel(Base):
    __tablename__ = "query_target_labels"

    normalized_query: Mapped[str] = mapped_column(Text, primary_key=True)
    target_unit_id: Mapped[str] = mapped_column(String, primary_key=True)

    raw_query: Mapped[str] = mapped_column(Text, nullable=False)
    workflow_id: Mapped[str] = mapped_column(String, nullable=False)
    recipe_name: Mapped[str] = mapped_column(String, nullable=False)

    relevance: Mapped[int] = mapped_column(
        Integer,
        server_default="1",
        default=1,
        nullable=False,
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return (
            f"<QueryTargetLabel(query='{self.normalized_query[:24]}...', "
            f"target='{self.target_unit_id}', relevance={self.relevance})>"
        )