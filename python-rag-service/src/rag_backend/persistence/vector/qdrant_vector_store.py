import logging
import uuid
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from rag_backend.core.models.inference.enums import VectorOutputKind
from rag_backend.core.models.inference.profiles import VectorStrategyConfig
from rag_backend.core.models.inference.vectors import NamedVectors
from rag_backend.core.models.pagination import Page
from rag_backend.core.models.unit_type import UnitType
from rag_backend.core.models.vector_inspection import (
    VectorCollectionDescription,
    VectorPointSummary,
    VectorSlot,
)
from rag_backend.core.rag.ingestion.enrichment_dto import (
    UnitContentEmbedding,
    UnitQuestionEmbeddings,
)
from rag_backend.core.rag.retrieval.types import (
    PayloadFilter,
    PrefetchSpec,
    QueryVector,
    ScoredCandidate,
)

logger = logging.getLogger(__name__)


# Static namespace for deterministic Qdrant point IDs.
NAMESPACE_RAG = uuid.NAMESPACE_DNS


def _content_point_id(unit_id: str) -> str:
    """The Qdrant point ID for a unit's content-point. One per unit."""
    return str(uuid.uuid5(NAMESPACE_RAG, f"{unit_id}::content"))


def _question_point_id(unit_id: str, text_hash: str) -> str:
    return str(uuid.uuid5(NAMESPACE_RAG, f"{unit_id}::question::{text_hash}"))


_QdrantQueryShape = Union[List[float], List[List[float]], models.SparseVector]


class QdrantVectorStore:

    def __init__(self, client: AsyncQdrantClient):
        self.client = client

    # ----------------------------------------------------------------
    # Collection lifecycle
    # ----------------------------------------------------------------

    async def collection_exists(self, collection_name: str) -> bool:
        """True if a collection with this name exists in Qdrant."""
        return await self.client.collection_exists(collection_name)

    async def list_collections(self) -> List[str]:
        result = await self.client.get_collections()
        return [c.name for c in result.collections]

    async def delete_collection(self, collection_name: str) -> None:
        await self.client.delete_collection(collection_name)
        logger.info(f"Deleted Qdrant collection '{collection_name}'.")

    async def initialize_collection(
        self,
        profiles: List[VectorStrategyConfig],
        collection_name: str,
    ) -> None:
        if not profiles:
            raise ValueError(
                "initialize_collection requires at least one profile; got empty list."
            )

        try:
            if await self.client.collection_exists(collection_name):
                logger.info(
                    f"Qdrant collection '{collection_name}' exists; dropping "
                    f"for clean recreate."
                )
                await self.client.delete_collection(collection_name)

            vectors_config: Dict[str, models.VectorParams] = {}
            sparse_vectors_config: Dict[str, models.SparseVectorParams] = {}

            for profile in profiles:
                field_name = profile.output_kind.value
                match profile.output_kind:
                    case VectorOutputKind.MULTIVECTOR:
                        vectors_config[field_name] = self._build_multivector_field(profile)
                    case VectorOutputKind.DENSE:
                        vectors_config[field_name] = self._build_dense_field(profile)
                    case VectorOutputKind.SPARSE:
                        sparse_vectors_config[field_name] = self._build_sparse_field(profile)

            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config or None,
            )

            await self.client.create_payload_index(
                collection_name=collection_name,
                field_name="vector_type",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

            kinds_summary = ", ".join(p.output_kind.value for p in profiles)
            logger.info(
                f"Created Qdrant collection '{collection_name}' with kinds: {kinds_summary}."
            )
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant collection: {e}")
            raise RuntimeError(f"Vector database initialization failed: {e}") from e

    @staticmethod
    def _build_multivector_field(profile: VectorStrategyConfig) -> models.VectorParams:
        return models.VectorParams(
            size=profile.dimensions,
            distance=models.Distance.COSINE,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM,
            ),
        )

    @staticmethod
    def _build_dense_field(profile: VectorStrategyConfig) -> models.VectorParams:
        return models.VectorParams(
            size=profile.dimensions,
            distance=models.Distance.COSINE,
        )

    @staticmethod
    def _build_sparse_field(profile: VectorStrategyConfig) -> models.SparseVectorParams:
        kwargs: Dict[str, Any] = {
            "index": models.SparseIndexParams(on_disk=False),
        }
        if getattr(profile, "sparse_modifier", None) == "idf":
            kwargs["modifier"] = models.Modifier.IDF
        return models.SparseVectorParams(**kwargs)

    # ----------------------------------------------------------------
    # Point construction
    # ----------------------------------------------------------------

    @staticmethod
    def _build_named_vector_payload(vectors: NamedVectors) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}

        if vectors.multivector is not None:
            payload[VectorOutputKind.MULTIVECTOR.value] = vectors.multivector

        if vectors.dense_vector is not None:
            payload[VectorOutputKind.DENSE.value] = vectors.dense_vector

        if vectors.sparse_vector:
            payload[VectorOutputKind.SPARSE.value] = models.SparseVector(
                indices=list(vectors.sparse_vector.keys()),
                values=list(vectors.sparse_vector.values()),
            )

        return payload

    @classmethod
    def _to_content_point(
        cls,
        embedding: UnitContentEmbedding,
    ) -> models.PointStruct | None:
        named = cls._build_named_vector_payload(embedding.vectors)
        if not named:
            return None

        unit = embedding.unit
        return models.PointStruct(
            id=_content_point_id(unit.id),
            vector=named,
            payload={
                "unit_id": unit.id,
                "unit_type": unit.unit_type.value,
                "vector_type": "content",
                "content": unit.content,
                "parent_id": unit.parent_id,
            },
        )

    @classmethod
    def _to_question_points(
        cls,
        embedding: UnitQuestionEmbeddings,
    ) -> List[models.PointStruct]:
        points: List[models.PointStruct] = []
        unit = embedding.unit

        for q in embedding.questions:
            named = cls._build_named_vector_payload(q.vectors)
            if not named:
                continue
            points.append(
                models.PointStruct(
                    id=_question_point_id(unit.id, q.text_hash),
                    vector=named,
                    payload={
                        "unit_id": unit.id,
                        "unit_type": unit.unit_type.value,
                        "vector_type": "question",
                        "question_text": q.text,
                        "text_hash": q.text_hash,
                        "parent_id": unit.parent_id,
                    },
                )
            )

        return points

    # ----------------------------------------------------------------
    # Upsert paths
    # ----------------------------------------------------------------

    async def upsert_content_points(
        self,
        embeddings: List[UnitContentEmbedding],
        collection_name: str,
    ) -> None:
        if not embeddings:
            return

        points = [p for p in (self._to_content_point(e) for e in embeddings) if p is not None]
        if not points:
            logger.warning(
                f"upsert_content_points: {len(embeddings)} embeddings yielded "
                f"zero points (all empty NamedVectors). Skipping."
            )
            return

        try:
            await self.client.upsert(
                collection_name=collection_name,
                points=points,
            )
            logger.info(f"Upserted {len(points)} content-points to '{collection_name}'.")
        except Exception as e:
            logger.error(f"Qdrant content-point upsert failed: {e}")
            raise

    async def upsert_question_points(
        self,
        embeddings: List[UnitQuestionEmbeddings],
        collection_name: str,
    ) -> None:
        if not embeddings:
            return

        unit_ids = [e.unit.id for e in embeddings]
        all_points: List[models.PointStruct] = []
        for embedding in embeddings:
            all_points.extend(self._to_question_points(embedding))

        try:
            existing_ids = await self._existing_question_point_ids(
                unit_ids, collection_name=collection_name,
            )
            current_ids = {str(p.id) for p in all_points}
            orphan_ids = list(existing_ids - current_ids)

            if orphan_ids:
                await self.client.delete(
                    collection_name=collection_name,
                    points_selector=models.PointIdsList(points=orphan_ids),
                )
                logger.info(
                    f"Deleted {len(orphan_ids)} orphan question-points for "
                    f"{len(unit_ids)} units from '{collection_name}'."
                )

            if all_points:
                await self.client.upsert(
                    collection_name=collection_name,
                    points=all_points,
                )
                logger.info(
                    f"Upserted {len(all_points)} question-points to '{collection_name}'."
                )
            elif orphan_ids:
                logger.info(
                    f"upsert_question_points: no new points for {len(unit_ids)} units; "
                    f"orphan deletion completed the operation."
                )
        except Exception as e:
            logger.error(f"Qdrant question-point upsert failed: {e}")
            raise

    # ----------------------------------------------------------------
    # Orphan scan
    # ----------------------------------------------------------------

    async def _existing_question_point_ids(
        self,
        unit_ids: List[str],
        collection_name: str,
    ) -> Set[str]:
        if not unit_ids:
            return set()

        existing_ids: Set[str] = set()
        next_offset = None

        while True:
            records, next_offset = await self.client.scroll(
                collection_name=collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="unit_id",
                            match=models.MatchAny(any=unit_ids),
                        ),
                        models.FieldCondition(
                            key="vector_type",
                            match=models.MatchValue(value="question"),
                        ),
                    ]
                ),
                with_payload=False,
                with_vectors=False,
                limit=256,
                offset=next_offset,
            )
            existing_ids.update(str(record.id) for record in records)
            if next_offset is None:
                break

        return existing_ids

    # ----------------------------------------------------------------
    # Read paths (Metadata / GC)
    # ----------------------------------------------------------------

    async def get_unit_ids_by_vector_type(
            self,
            collection_name: str
    ) -> Tuple[Set[str], Set[str]]:
        content_ids: Set[str] = set()
        question_ids: Set[str] = set()

        if not await self.collection_exists(collection_name):
            return content_ids, question_ids

        next_offset = None
        while True:
            records, next_offset = await self.client.scroll(
                collection_name=collection_name,
                limit=1000,
                with_payload=["unit_id", "vector_type"],
                with_vectors=False,
                offset=next_offset,
            )
            for r in records:
                if not r.payload:
                    continue

                unit_id = r.payload.get("unit_id")
                vector_type = r.payload.get("vector_type")

                if unit_id is None or vector_type is None:
                    continue

                if vector_type == "content":
                    content_ids.add(unit_id)
                elif vector_type == "question":
                    question_ids.add(unit_id)

            if next_offset is None:
                break

        return content_ids, question_ids

    async def get_points_count(self, collection_name: str) -> Optional[int]:
        try:
            info = await self.client.get_collection(collection_name)
            return info.points_count
        except Exception as e:
            logger.warning(
                f"get_points_count: failed to read collection "
                f"'{collection_name}': {e}"
            )
            return None

    # ----------------------------------------------------------------
    # Read paths (Retrieval) -- VectorReadPort
    # ----------------------------------------------------------------

    async def search(
        self,
        query_vector: QueryVector,
        named_slot: str,
        payload_filter: PayloadFilter,
        top_k: int,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        response = await self.client.query_points(
            collection_name=collection_name,
            query=self._to_qdrant_query(query_vector),
            using=named_slot,
            query_filter=self._build_qdrant_filter(payload_filter),
            limit=top_k,
            with_payload=True,
        )
        return [
            ScoredCandidate(unit_id=point.payload["unit_id"], score=point.score)
            for point in response.points
        ]

    async def hybrid_search(
        self,
        prefetch: Sequence[PrefetchSpec],
        fusion: Literal["rrf", "dbsf"],
        top_k: int,
        collection_name: str,
    ) -> List[ScoredCandidate]:
        fusion_kind = {
            "rrf": models.Fusion.RRF,
            "dbsf": models.Fusion.DBSF,
        }[fusion]

        qdrant_prefetch = [
            models.Prefetch(
                query=self._to_qdrant_query(spec.query_vector),
                using=spec.named_slot,
                filter=self._build_qdrant_filter(spec.payload_filter),
                limit=spec.limit,
            )
            for spec in prefetch
        ]

        response = await self.client.query_points(
            collection_name=collection_name,
            prefetch=qdrant_prefetch,
            query=models.FusionQuery(fusion=fusion_kind),
            limit=top_k,
            with_payload=True,
        )
        return [
            ScoredCandidate(unit_id=point.payload["unit_id"], score=point.score)
            for point in response.points
        ]

    # ----------------------------------------------------------------
    # Read paths (Inspection) -- VectorReadPort
    # ----------------------------------------------------------------

    async def scroll_points(
        self,
        collection_name: str,
        cursor: Optional[str],
        limit: int,
    ) -> Page[VectorPointSummary]:
        if limit < 1:
            raise ValueError(f"scroll_points: limit must be >= 1, got {limit}.")

        records, next_offset = await self.client.scroll(
            collection_name=collection_name,
            offset=cursor,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        items = [self._to_point_summary(r) for r in records]
        next_cursor = str(next_offset) if next_offset is not None else None
        return Page[VectorPointSummary](
            items=items,
            next_cursor=next_cursor,
            total=None,
        )

    async def describe_collection(
        self,
        collection_name: str,
    ) -> VectorCollectionDescription:
        info = await self.client.get_collection(collection_name)
        return self._to_collection_description(collection_name, info)

    # ----------------------------------------------------------------
    # Inspection translators
    # ----------------------------------------------------------------

    @staticmethod
    def _to_point_summary(record: models.Record) -> VectorPointSummary:
        payload = record.payload or {}
        raw_unit_type = payload.get("unit_type")
        return VectorPointSummary(
            point_id=str(record.id),
            unit_id=payload["unit_id"],
            vector_type=payload["vector_type"],
            parent_id=payload.get("parent_id"),
            unit_type=UnitType(raw_unit_type) if raw_unit_type else None,
            text_hash=payload.get("text_hash"),
        )

    @staticmethod
    def _to_collection_description(
        collection_name: str,
        info: models.CollectionInfo,
    ) -> VectorCollectionDescription:
        slots: List[VectorSlot] = []

        vectors_cfg = info.config.params.vectors
        if isinstance(vectors_cfg, dict):
            for name, vp in vectors_cfg.items():
                kind = (
                    VectorOutputKind.MULTIVECTOR
                    if getattr(vp, "multivector_config", None) is not None
                    else VectorOutputKind.DENSE
                )
                slots.append(
                    VectorSlot(
                        name=name,
                        output_kind=kind,
                        dimensions=vp.size,
                    )
                )

        sparse_cfg = info.config.params.sparse_vectors
        if sparse_cfg:
            for name in sparse_cfg.keys():
                slots.append(
                    VectorSlot(
                        name=name,
                        output_kind=VectorOutputKind.SPARSE,
                        dimensions=None,
                    )
                )

        return VectorCollectionDescription(
            collection_name=collection_name,
            points_count=info.points_count or 0,
            slots=slots,
        )

    # ----------------------------------------------------------------
    # Read-side translators
    # ----------------------------------------------------------------

    @staticmethod
    def _to_qdrant_query(query_vector: QueryVector) -> _QdrantQueryShape:
        match query_vector.output_kind:
            case VectorOutputKind.DENSE:
                return query_vector.values
            case VectorOutputKind.MULTIVECTOR:
                return query_vector.values
            case VectorOutputKind.SPARSE:
                return models.SparseVector(
                    indices=list(query_vector.values.keys()),
                    values=list(query_vector.values.values()),
                )

    @staticmethod
    def _build_qdrant_filter(payload_filter: PayloadFilter) -> Optional[models.Filter]:
        must: List[models.FieldCondition] = []
        if payload_filter.vector_type is not None:
            must.append(models.FieldCondition(
                key="vector_type",
                match=models.MatchValue(value=payload_filter.vector_type),
            ))
        if payload_filter.parent_id is not None:
            must.append(models.FieldCondition(
                key="parent_id",
                match=models.MatchValue(value=payload_filter.parent_id),
            ))
        if payload_filter.unit_type is not None:
            must.append(models.FieldCondition(
                key="unit_type",
                match=models.MatchValue(value=payload_filter.unit_type.value),
            ))
        return models.Filter(must=must) if must else None