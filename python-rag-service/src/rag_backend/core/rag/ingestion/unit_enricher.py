# rag-tier: outer
"""EnricherService: AI enrichment operations for the ingestion stage.
"""
import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List

from rag_backend.core.ports.inference import EmbeddingPort, GenerationPort
from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.unit_type import UnitType
from rag_backend.core.models.inference.task_configs import QuOTEConfig
from rag_backend.core.models.law_unit import LawUnitCreate
from rag_backend.core.models.inference.vectors import (
    VECTOR_FIELD_FOR_KIND,
    NamedVectors,
)
from rag_backend.core.rag.ingestion.enrichment_dto import GeneratedQuestion, GeneratedQuestions, UnitContentEmbedding, \
    QuestionWithVectors, UnitQuestionEmbeddings

logger = logging.getLogger(__name__)


# Truncation length for the SHA-256 hex digest used as the
# content-addressed question identity. 16 hex chars = 64 bits of
# entropy, ample for the per-unit uniqueness scale.
_HASH_PREFIX_LEN = 16


def _hash_question(text: str) -> str:
    """Compute the content-addressed identity for a question text.

    Same text in -> same hash out, deterministically across runs.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_PREFIX_LEN]


class EnricherService:
    """AI enrichment for the ingestion stage.
    """

    def __init__(
        self,
        embedder: EmbeddingPort,
        generator: GenerationPort,
    ) -> None:
        self._embedder = embedder
        self._generator = generator

    # ----------------------------------------------------------------
    # Question generation
    # ----------------------------------------------------------------

    async def generate_questions_batch(
        self,
        units: List[LawUnitCreate],
        quote_config: QuOTEConfig,
    ) -> List[GeneratedQuestions]:
        """Generate hypothetical questions for each unit under quote_config.
        """
        logger.info(f"Generating questions for {len(units)} units...")
        tasks = [self._generate_for_unit(unit, quote_config) for unit in units]
        results = await asyncio.gather(*tasks)
        logger.info("Question generation complete.")
        return results

    async def _generate_for_unit(
        self,
        unit: LawUnitCreate,
        quote_config: QuOTEConfig,
    ) -> GeneratedQuestions:
        if unit.unit_type in (UnitType.CHAPTER, UnitType.SECTION):
            return GeneratedQuestions(
                unit=unit,
                questions=[],
                generation_model=quote_config.llm.model,
            )

        texts = await self._call_llm_for_questions(unit.content, quote_config)
        questions = [
            GeneratedQuestion(text=text, text_hash=_hash_question(text))
            for text in texts
        ]
        return GeneratedQuestions(
            unit=unit,
            questions=questions,
            generation_model=quote_config.llm.model,
        )

    async def _call_llm_for_questions(
        self,
        content: str,
        quote_config: QuOTEConfig,
    ) -> List[str]:
        """Call the LLM with the QuOTE prompt; return deduplicated question texts.
        """
        prompt = quote_config.prompt.format(
            count=quote_config.question_count,
            content=content,
        )
        try:
            response_text = await self._generator.generate(
                prompt=prompt,
                profile=quote_config.llm,
            )
            result = json.loads(response_text)
            raw_questions = result.get("questions", [])[:quote_config.question_count]
            # dict.fromkeys preserves first-seen order while dropping dupes.
            return list(dict.fromkeys(raw_questions))
        except Exception as e:
            logger.error(f"QuOTE question generation failed: {e}")
            return []

    # ----------------------------------------------------------------
    # Content embedding
    # ----------------------------------------------------------------

    async def embed_content_batch(
        self,
        units: List[LawUnitCreate],
        profiles: List[VectorStrategyConfig],
    ) -> List[UnitContentEmbedding]:
        """Embed each unit's content text under each profile.

        Embeds under ``mode=DOCUMENT``: content is the indexed side
        of the retrieval contract. One batched embed call per profile;
        per-profile failures degrade gracefully -- the unit still
        ships with whatever vectors succeeded.
        """
        if not units:
            return []
        if not profiles:
            raise ValueError("embed_content_batch requires at least one profile.")

        texts = [u.content for u in units]
        results_by_profile = await self._embed_under_profiles(
            texts, profiles, mode=EmbeddingMode.DOCUMENT,
        )

        out: List[UnitContentEmbedding] = []
        for idx, unit in enumerate(units):
            vectors = self._gather_vectors_at_index(results_by_profile, profiles, idx)
            out.append(UnitContentEmbedding(unit=unit, vectors=vectors))
        return out

    # ----------------------------------------------------------------
    # Question embedding
    # ----------------------------------------------------------------

    async def embed_questions_batch(
        self,
        unit_questions: List[GeneratedQuestions],
        profiles: List[VectorStrategyConfig],
    ) -> List[UnitQuestionEmbeddings]:
        """Embed the questions in each ``GeneratedQuestions`` under each profile.

        Embeds under ``mode=QUERY``: hypothetical questions are
        queries-stored-as-document-side-data (synthetic short
        sentences indexed in Qdrant to match against incoming
        queries). They share a vector space with retrieve-side
        queries by construction. See SL-0001.

        Flattens all questions across all units into a single embed
        call per profile (much more efficient than per-unit), then
        redistributes the results back to per-unit grouping. Units
        with empty question lists pass through with an empty
        ``questions`` field.
        """
        if not unit_questions:
            return []
        if not profiles:
            raise ValueError("embed_questions_batch requires at least one profile.")

        # Flatten with breadcrumbs so we can split results back per-unit.
        flat_texts: List[str] = []
        flat_hashes: List[str] = []
        unit_spans: List[tuple[int, int]] = []
        cursor = 0
        for uq in unit_questions:
            start = cursor
            for q in uq.questions:
                flat_texts.append(q.text)
                flat_hashes.append(q.text_hash)
                cursor += 1
            unit_spans.append((start, cursor))

        if not flat_texts:
            # All units have empty question lists.
            return [
                UnitQuestionEmbeddings(unit=uq.unit, questions=[])
                for uq in unit_questions
            ]

        results_by_profile = await self._embed_under_profiles(
            flat_texts, profiles, mode=EmbeddingMode.QUERY,
        )

        out: List[UnitQuestionEmbeddings] = []
        for uq, (start, end) in zip(unit_questions, unit_spans):
            questions_out: List[QuestionWithVectors] = []
            for flat_idx in range(start, end):
                vectors = self._gather_vectors_at_index(
                    results_by_profile, profiles, flat_idx,
                )
                questions_out.append(
                    QuestionWithVectors(
                        text=flat_texts[flat_idx],
                        text_hash=flat_hashes[flat_idx],
                        vectors=vectors,
                    )
                )
            out.append(UnitQuestionEmbeddings(unit=uq.unit, questions=questions_out))
        return out

    # ----------------------------------------------------------------
    # Internal embedding helpers
    # ----------------------------------------------------------------

    async def _embed_under_profiles(
        self,
        texts: List[str],
        profiles: List[VectorStrategyConfig],
        mode: EmbeddingMode,
    ) -> List[Any]:
        """Run all profiles concurrently over the same text list.

        ``mode`` is the caller-declared embedding intent forwarded
        verbatim to every profile's embed call. Returns one result
        per profile, aligned to the ``profiles`` list. On per-profile
        failure the corresponding entry is the Exception and callers
        degrade gracefully.
        """
        return await asyncio.gather(
            *(self._embedder.embed(texts=texts, profile=p, mode=mode) for p in profiles),
            return_exceptions=True,
        )

    @staticmethod
    def _gather_vectors_at_index(
        results_by_profile: List[Any],
        profiles: List[VectorStrategyConfig],
        idx: int,
    ) -> NamedVectors:
        """Pick out the idx-th vector from each profile's result and pack
        into a NamedVectors, indexed by output_kind.

        Profile failures (Exception in the result list) are logged and
        skipped; the unit still ships with whatever succeeded.
        """
        bundle: Dict[str, Any] = {}
        for profile, result in zip(profiles, results_by_profile):
            if isinstance(result, Exception):
                logger.warning(
                    f"Embedding failed for profile {profile.model!r} "
                    f"(kind={profile.output_kind.value}): {result}"
                )
                continue
            field = VECTOR_FIELD_FOR_KIND[profile.output_kind]
            bundle[field] = result[idx]
        return NamedVectors(**bundle)