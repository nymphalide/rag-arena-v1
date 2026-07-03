"""Generation bundle composition (boot-time).
"""
from __future__ import annotations

import logging

from rag_backend.core.rag.generation.context_expander import ContextExpander
from rag_backend.core.rag.generation.generator import Generator
from rag_backend.service_layer.orchestrators.generation.bundles import GenerationBundle
from rag_backend.service_layer.orchestrators.generation.steps import GenerationSteps
from typing import Any, Protocol

class GenerationContainer(Protocol):
    async def inference_service(self) -> Any: ...
    async def walks(self) -> Any: ...
    @property
    def unit_of_work(self) -> Any: ...

logger = logging.getLogger(__name__)


async def _compose_generation_bundle(
    container: GenerationContainer,
) -> GenerationBundle:
    # ---- 1. Resolve container ports + facades ------------------------------
    inference_service = await container.inference_service()
    walks = await container.walks()
    uow_factory = container.unit_of_work  # Factory provider; IS the factory.

    # ---- 2. Domain engines -------------------------------------------------
    context_expander = ContextExpander(walks=walks)
    # InferenceService structurally satisfies GenerationPort -- one
    # of its five role-port surfaces (CORE-0002 / ports.inference).
    generator = Generator(generation_port=inference_service)

    # ---- 3. Step class -----------------------------------------------------
    generation_steps = GenerationSteps(
        context_expander=context_expander,
        generator=generator,
        uow_factory=uow_factory,
    )

    logger.info(
        "Generation bundle composed: context_expander=%s, generator=%s.",
        type(context_expander).__name__,
        type(generator).__name__,
    )

    return GenerationBundle(generation=generation_steps)
