"""Worker-wide bundle composition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_backend.service_layer.orchestrators.generation.bundles import (
        GenerationBundle,
    )
    from rag_backend.service_layer.orchestrators.inference_lifecycle.bundle import (
        InferenceLifecycleBundle,
    )
    from rag_backend.service_layer.orchestrators.ingestion.bundle import (
        IngestionBundle,
    )
    from rag_backend.service_layer.orchestrators.retrieval.bundles import (
        RetrievalBundle,
    )


@dataclass(frozen=True)
class WorkerBundle:

    ingestion: "IngestionBundle"
    inference_lifecycle: "InferenceLifecycleBundle"
    retrieval: "RetrievalBundle"
    generation: "GenerationBundle"


def bind_all(bundle: WorkerBundle) -> None:
    from rag_backend.service_layer.orchestrators.generation.workflows import (
        bind_bundle as bind_generation_bundle,
    )
    from rag_backend.service_layer.orchestrators.ingestion.workflows import (
        bind_bundle as bind_ingestion_bundle,
        bind_worker_bundle as bind_ingestion_worker_bundle,
    )
    from rag_backend.service_layer.orchestrators.retrieval.workflows import (
        bind_bundle as bind_retrieval_bundle,
    )

    bind_ingestion_bundle(bundle.ingestion)
    bind_ingestion_worker_bundle(bundle)
    bind_retrieval_bundle(bundle.retrieval)
    bind_generation_bundle(bundle.generation)