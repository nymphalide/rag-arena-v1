"""Inference-lifecycle stage bundle.
"""
from dataclasses import dataclass

from rag_backend.service_layer.orchestrators.inference_lifecycle.steps import (
    InferenceLifecycleSteps,
)


@dataclass(frozen=True)
class InferenceLifecycleBundle:

    lifecycle: InferenceLifecycleSteps