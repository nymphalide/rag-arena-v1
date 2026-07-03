"""Resolution layer -- typed configuration assembly.
"""
from rag_backend.resolution.generation_config import resolve_generation_config
from rag_backend.resolution.graph_config import (
    resolve_clustering_config,
    resolve_extraction_config,
    resolve_graph_config,
)
from rag_backend.resolution.ingestion_config import resolve_quote_config
from rag_backend.resolution.lawunit_config import resolve_lawunit_config
from rag_backend.resolution.presets import load_preset
from rag_backend.resolution.provenance import (
    FieldProvenance,
    ProvenanceTree,
    Source,
    trace_overlay,
)
from rag_backend.resolution.retrieval_config import (
    resolve_reranker_profile,
    resolve_retrieval_config,
)
from rag_backend.resolution.run_config import resolve_run_config
from rag_backend.resolution.slot_overlay import overlay_slots
from rag_backend.resolution.vector_config import (
    resolve_profile,
    resolve_profiles,
    resolve_vector_config,
)
from rag_backend.resolution.walk_config import resolve_walk_spec

__all__ = [
    "FieldProvenance",
    "ProvenanceTree",
    "Source",
    "load_preset",
    "overlay_slots",
    "resolve_clustering_config",
    "resolve_extraction_config",
    "resolve_generation_config",
    "resolve_graph_config",
    "resolve_lawunit_config",
    "resolve_profile",
    "resolve_profiles",
    "resolve_quote_config",
    "resolve_reranker_profile",
    "resolve_retrieval_config",
    "resolve_run_config",
    "resolve_vector_config",
    "resolve_walk_spec",
    "trace_overlay",
]