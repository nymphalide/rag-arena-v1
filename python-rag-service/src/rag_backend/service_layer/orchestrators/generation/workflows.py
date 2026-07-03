"""DBOS workflow layer for the generation stage.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from dbos import DBOS  # type: ignore

from rag_backend.core.rag.generation.prompt import build_prompt
from rag_backend.core.rag.generation.types import GenerationConfig, GenerationResult
from rag_backend.service_layer.orchestrators.generation.bundles import GenerationBundle
from rag_backend.service_layer.orchestrators.generation.payloads import decode_config

logger = logging.getLogger(__name__)


# =============================================================================
# Bundle slot
# =============================================================================


_bundle: Optional[GenerationBundle] = None

_UNBOUND_MSG = (
    "Generation workflow invoked before bind_bundle() ran. The worker "
    "composition root must call bind_all(WorkerBundle) before "
    "launch_dbos()."
)


def bind_bundle(bundle: GenerationBundle) -> None:
    """Bind the generation bundle. Called once at worker boot (LAW-15.e)."""
    global _bundle
    if _bundle is not None:
        raise RuntimeError(
            "bind_bundle() called twice for the generation stage. The "
            "worker composition root must bind exactly once at boot, "
            "before launch_dbos()."
        )
    _bundle = bundle


# =============================================================================
# generate -- the only workflow in the generation stage
# =============================================================================


@DBOS.workflow()
async def generate(config_json: Dict[str, Any]) -> GenerationResult:
    assert _bundle is not None, _UNBOUND_MSG
    b = _bundle
    cfg = decode_config(GenerationConfig, config_json)

    # 1. Source card lookup.
    card = await b.generation.fetch_source_run_card(
        cfg.source_run_card_workflow_id,
    )

    # 2. Seed slice. Pure transform; not a step.
    seed_chunks = list(card.chunks[: cfg.chunk_count])

    # 3. Context expansion + hydration.
    chunks_with_neighbours = await b.generation.expand_and_hydrate(
        seed_chunks=seed_chunks,
        spec=cfg.context_spec,
    )

    # 4. Prompt assembly. Pure function; not a step.
    prompt = build_prompt(
        query=card.query,
        chunks_with_neighbours=chunks_with_neighbours,
    )

    # 5. LLM call.
    response_text, latency_ms = await b.generation.generate(
        prompt=prompt,
        profile=cfg.profile,
    )

    # 6. Assemble durable result.
    return GenerationResult(
        query=card.query,
        response=response_text,
        prompt_snapshot=prompt,
        profile_snapshot=cfg.profile,
        profile_name=cfg.profile_name,
        source_run_card_workflow_id=cfg.source_run_card_workflow_id,
        chunks_with_neighbours=chunks_with_neighbours,
        latency_ms=latency_ms,
    )