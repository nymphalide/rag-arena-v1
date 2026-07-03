"""Generation-stage bundle of step-method providers.
"""
from dataclasses import dataclass

from rag_backend.service_layer.orchestrators.generation.steps import GenerationSteps


@dataclass(frozen=True)
class GenerationBundle:
    """The generation stage's step class, ready for binding."""

    generation: GenerationSteps
