"""Idempotency-guarded binding of the retrieval bundle.
"""
from __future__ import annotations

from rag_backend.service_layer.orchestrators.retrieval import workflows
from rag_backend.service_layer.orchestrators.retrieval.bundles import RetrievalBundle


def bind_bundle(bundle: RetrievalBundle) -> None:
    """Bind the retrieval bundle. Called once at worker boot.
    """
    if workflows._bundle is not None:
        raise RuntimeError(
            "bind_bundle() called twice for the retrieval stage. The "
            "worker composition root must bind exactly once at boot, "
            "before launch_dbos()."
        )
    workflows._bundle = bundle
