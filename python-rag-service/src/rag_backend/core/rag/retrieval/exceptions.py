# rag-tier: none
"""Retrieval-stage domain exceptions.
"""
from typing import Optional, Sequence

from rag_backend.core.models.inference.profiles import InProcessRerankerProfile


class EmptyConceptsError(Exception):
    """No concepts extracted from the query.
    """

    def __init__(self, query: str) -> None:
        self.query = query
        super().__init__(
            f"No concepts extracted from query {query!r}; the "
            f"concept-anchored graph recipe has nothing to seed from."
        )


class JudgeProfileDriftError(Exception):
    """Cards under comparison disagree on which judge profile they used.
    """

    def __init__(
        self,
        snapshots: Sequence[Optional[InProcessRerankerProfile]],
    ) -> None:
        self.snapshots = tuple(snapshots)
        super().__init__(
            f"Cross-card metrics require a uniform judge profile across "
            f"cards; got {len(set(s.model_dump_json() if s else None for s in snapshots))} "
            f"distinct snapshots."
        )


class RerankerSettingDriftError(Exception):
    """Cards under comparison disagree on their reranker setting.
    """

    def __init__(
        self,
        snapshots: Sequence[Optional[InProcessRerankerProfile]],
    ) -> None:
        self.snapshots = tuple(snapshots)
        super().__init__(
            "Cross-card metrics require uniform reranker setting across "
            "cards (all reranked by the same profile, or none reranked); "
            "the snapshots differ."
        )


class QueryDriftError(Exception):
    """Cards under comparison disagree on the query.
    """

    def __init__(self, queries: Sequence[str]) -> None:
        self.queries = tuple(queries)
        super().__init__(
            f"Cross-card metrics require a uniform query across cards "
            f"(RBO between rankings of different queries is undefined); "
            f"got {len(set(queries))} distinct queries."
        )


class CacheKeyDriftError(Exception):
    """Cards under comparison disagree on the ingested collection.
    """

    def __init__(self, cache_keys: Sequence[str]) -> None:
        self.cache_keys = tuple(cache_keys)
        super().__init__(
            f"Cross-card metrics require a uniform cache_key across "
            f"cards (comparing rankings over different corpora is not "
            f"meaningful); got {len(set(cache_keys))} distinct keys."
        )


class DuplicateWorkflowIdsError(Exception):
    """The same workflow id appears more than once in a compare set."""

    def __init__(self, workflow_ids: Sequence[str]) -> None:
        self.workflow_ids = tuple(workflow_ids)
        super().__init__(
            f"Workflow ids must be unique within one compare set; "
            f"got {list(workflow_ids)!r}."
        )


class QuoteArmNotIngestedError(Exception):
    """The QuOTE arm has not completed for the target cache_key.
    """

    def __init__(self, cache_key: str) -> None:
        self.cache_key = cache_key
        super().__init__(
            f"QuOTE arm not ingested for cache_key={cache_key[:12]!r}; "
            f"the questions_embedded_at timestamp is NULL. Run "
            f"ingestion's questions-embed arm before this recipe."
        )