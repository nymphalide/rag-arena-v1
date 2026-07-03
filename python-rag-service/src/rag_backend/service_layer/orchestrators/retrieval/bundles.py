"""Retrieval-stage bundle of step-method providers.
"""
from dataclasses import dataclass

from rag_backend.service_layer.orchestrators.retrieval.steps import (
    CacheRecordSteps,
    HydrationSteps,
    LabelsSteps,
    MetricsSteps,
    QueryProcessingSteps,
    RerankerSteps,
    RetrievalSteps,
)


@dataclass(frozen=True)
class RetrievalBundle:

    query_processing: QueryProcessingSteps
    retrieval: RetrievalSteps
    reranker: RerankerSteps
    hydration: HydrationSteps
    metrics: MetricsSteps
    cache_records: CacheRecordSteps
    labels: LabelsSteps
    collection_name_prefix: str
