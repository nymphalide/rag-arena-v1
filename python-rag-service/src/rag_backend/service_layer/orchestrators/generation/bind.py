"""Idempotency-guarded binding of the generation bundle.
"""
from __future__ import annotations

from rag_backend.service_layer.orchestrators.generation import workflows
from rag_backend.service_layer.orchestrators.generation.bundles import GenerationBundle


def bind_bundle(bundle: GenerationBundle) -> None:
    if workflows._bundle is not None:
        raise RuntimeError(
            "bind_bundle() called twice for the generation stage. The "
            "worker composition root must bind exactly once at boot, "
            "before launch_dbos()."
        )
    workflows._bundle = bundle
