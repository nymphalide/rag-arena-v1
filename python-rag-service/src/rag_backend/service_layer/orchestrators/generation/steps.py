"""DBOS step layer for the generation stage.
"""
from __future__ import annotations

from typing import Awaitable, Callable, List, Sequence, Set, Tuple

from dbos import DBOS, DBOSConfiguredInstance  # type: ignore
from pydantic import ValidationError

from rag_backend.core.models.inference.profiles import GenerationStrategyConfig
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.rag.generation.context_expander import ContextExpander
from rag_backend.core.rag.generation.exceptions import SourceRunCardNotFoundError
from rag_backend.core.rag.generation.generator import Generator
from rag_backend.core.rag.generation.types import ChunkWithNeighbours
from rag_backend.core.rag.retrieval.types import RetrievedChunk, RunCard
from rag_backend.core.rag.walks.types import WalkSpec


UoWFactory = Callable[[], Awaitable[UnitOfWorkPort]]


# =============================================================================
# GenerationSteps -- the single step class for the stage
# =============================================================================


@DBOS.dbos_class()
class GenerationSteps(DBOSConfiguredInstance):

    def __init__(
        self,
        context_expander: ContextExpander,
        generator: Generator,
        uow_factory: UoWFactory,
    ) -> None:
        # Positional instance_id dodges the SDK docs-disagreement on
        # the keyword name; matches the retrieval steps' pattern.
        super().__init__("generation.steps")
        self._context_expander = context_expander
        self._generator = generator
        self._uow_factory = uow_factory

    # ---- fetch_source_run_card ---------------------------------------------

    @DBOS.step()
    async def fetch_source_run_card(self, workflow_id: str) -> RunCard:
        handle = await DBOS.retrieve_workflow_async(workflow_id)
        result = await handle.get_result()
        if isinstance(result, RunCard):
            return result
        try:
            return RunCard.model_validate(result)
        except ValidationError as exc:
            raise SourceRunCardNotFoundError(
                workflow_id=workflow_id,
                reason="workflow result does not validate as a RunCard",
            ) from exc

    # ---- expand_and_hydrate ------------------------------------------------

    @DBOS.step(
        retries_allowed=True,
        max_attempts=3,
        interval_seconds=2.0,
        backoff_rate=2.0,
    )
    async def expand_and_hydrate(
        self,
        seed_chunks: Sequence[RetrievedChunk],
        spec: WalkSpec,
    ) -> List[ChunkWithNeighbours]:
        plan = await self._context_expander.neighbour_ids(seed_chunks, spec)

        neighbour_ids: Set[str] = set()
        for ancestors, references in plan.values():
            neighbour_ids.update(ancestors)
            neighbour_ids.update(references)
        seed_ids = {c.unit_id for c in seed_chunks}
        new_ids = sorted(neighbour_ids - seed_ids)

        if new_ids:
            async with await self._uow_factory() as uow:
                rows = await uow.law_units.get_by_ids(new_ids)
            units_by_id = {row.id: row for row in rows}
        else:
            units_by_id = {}

        return self._context_expander.assemble(
            seed_chunks=seed_chunks,
            plan=plan,
            units_by_id=units_by_id,
        )

    # ---- generate ----------------------------------------------------------

    @DBOS.step(retries_allowed=False)
    async def generate(
        self,
        prompt: str,
        profile: GenerationStrategyConfig,
    ) -> Tuple[str, int]:
        return await self._generator.generate(prompt=prompt, profile=profile)