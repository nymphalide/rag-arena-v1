# rag-tier: outer
from typing import Mapping, Sequence, Tuple, Type

from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.vectors import NamedVectors
from rag_backend.core.models.law_unit import LawUnitCreate
from rag_backend.core.ports.inference import SpanEmbeddingPort
from rag_backend.core.rag.ingestion.enrichment_dto import UnitContentEmbedding
from rag_backend.core.rag.ingestion.exceptions import MacroTextOverflowError
from rag_backend.core.rag.walks.coordinator import Walks
from rag_backend.core.rag.walks.types import WalkRole, WalkedUnit


_SPECIAL_TOKENS_OVERHEAD: int = 2


class LateChunker:
    """Pool the seed's contextualized token embeddings into a single vector.
    """

    RECOVERABLE_PER_SEED: Tuple[Type[Exception], ...] = (
        MacroTextOverflowError,
    )

    def __init__(self, span_embedder: SpanEmbeddingPort) -> None:
        """Binds the span-embedding port.
        """
        self._span_embedder = span_embedder

    async def chunk(
        self,
        seed: LawUnitCreate,
        walked: Sequence[WalkedUnit],
        contents: Mapping[str, str],
        profile: VectorStrategyConfig,
    ) -> UnitContentEmbedding:
        """Produce the contextual late-chunked embedding for ``seed``.

        """
        # 1. Assemble macro_text + per-unit char spans. Pure function;
        #    no I/O. The seed's char span lives at the index where its
        #    WalkedUnit appears in `walked`.
        result = Walks.assemble(walked, contents)
        seed_idx = next(
            i for i, w in enumerate(walked) if w.role == WalkRole.SEED
        )

        # 2. Token-budget guard. Defensive max_tokens check first;
        #    validate_profile already enforced this at resolution time.
        if profile.max_tokens is None:
            raise ValueError(
                f"Late chunking requires profile.max_tokens; none set "
                f"on {profile.model!r}. validate_profile should have "
                f"caught this at resolution time -- a config-layer bug."
            )
        effective_budget = profile.max_tokens - _SPECIAL_TOKENS_OVERHEAD

        token_count = await self._span_embedder.count_tokens(
            result.macro_text, profile,
        )
        if token_count > effective_budget:
            raise MacroTextOverflowError(
                unit_id=seed.id,
                model=profile.model,
                token_count=token_count,
                max_tokens=effective_budget,
            )

        # 3. One forward pass, one pooled vector. The gateway mean-
        #    pools the tokens whose offsets intersect the seed's char
        #    span; the surrounding ancestor / descendant / reference
        #    text serves as bidirectional context for those token
        #    embeddings (that's the whole point of late chunking).
        [vector] = await self._span_embedder.embed_with_spans(
            text=result.macro_text,
            char_spans=[result.unit_char_spans[seed_idx]],
            profile=profile,
        )

        # 4. Wrap as the standard NamedVectors envelope so the merge
        #    site in Phase 3.3's _run_content_arm sees the same shape
        #    the non-late-chunking branch produces.
        return UnitContentEmbedding(
            unit=seed,
            vectors=NamedVectors(dense_vector=vector),
        )