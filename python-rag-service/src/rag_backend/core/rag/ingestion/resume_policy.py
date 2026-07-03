# rag-tier: outer
"""Ingestion resume policy: which arms actually need to run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from rag_backend.core.models.cache_record import CacheRecordResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArmRequest:
    """What the caller is asking ingestion to do.

    Three independent toggles, matching the three arms of the ingestion
    pipeline. Each is a boolean intent, before resume elision.
    """
    regenerate_questions: bool
    embed_content: bool
    embed_questions: bool


@dataclass(frozen=True)
class ArmPlan:
    """The arms that will actually run after resume elision.

    Same shape as ArmRequest, but post-policy: an arm the request asked
    for can be elided to False if the cache record shows it is already
    complete for this content-addressed identity (and force is not set).

    `is_noop` is True when every requested arm has been elided -- the
    caller can short-circuit the whole run.
    """
    regenerate_questions: bool
    embed_content: bool
    embed_questions: bool

    @property
    def is_noop(self) -> bool:
        return not (
            self.regenerate_questions
            or self.embed_content
            or self.embed_questions
        )


def resolve_arm_plan(
    request: ArmRequest,
    record: Optional[CacheRecordResponse],
    force: bool,
) -> ArmPlan:
    """Combine request, prior completion state, and force into the plan.

    Elision rules:

      - force=True OR no prior record => run exactly what was requested.
        No elision possible: there is nothing durable to reuse from.

      - embed_content is elided iff the record shows
        content_embedded_at is set (the content arm completed at least
        once for this cache_key).

      - embed_questions is elided iff the record shows
        questions_embedded_at is set.

      - regenerate_questions is NEVER elided. Question regeneration is
        the source of new content, not a cache target -- the caller
        asking for it is asking for fresh generation, full stop.

    The cache_key the record was looked up by encodes
    (profiles + QuOTE config + corpus version), so an elision here
    means "this exact technique configuration has already produced this
    artifact" -- a content-addressed guarantee, not a heuristic.
    """
    if force or record is None:
        return ArmPlan(
            regenerate_questions=request.regenerate_questions,
            embed_content=request.embed_content,
            embed_questions=request.embed_questions,
        )

    content_eff = request.embed_content and (record.content_embedded_at is None)
    q_embed_eff = request.embed_questions and (record.questions_embedded_at is None)

    if request.embed_content and not content_eff:
        logger.info(
            "Resume elision: skipping content arm "
            "(already complete for this cache_key)."
        )
    if request.embed_questions and not q_embed_eff:
        logger.info(
            "Resume elision: skipping question-embedding arm "
            "(already complete for this cache_key)."
        )

    return ArmPlan(
        regenerate_questions=request.regenerate_questions,
        embed_content=content_eff,
        embed_questions=q_embed_eff,
    )