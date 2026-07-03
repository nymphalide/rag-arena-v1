"""Top-level run-configuration assembler.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rag_backend.core.models.run_config import RunConfig, SharedConfig
from rag_backend.resolution.graph_config import resolve_graph_config
from rag_backend.resolution.lawunit_config import resolve_lawunit_config
from rag_backend.resolution.provenance import ProvenanceTree
from rag_backend.resolution.vector_config import resolve_vector_config


def resolve_run_config(
    profile_names: List[str],
    preset_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    graph_embedding_profile_name: Optional[str] = None,
    force: bool = False,
    regenerate_questions: bool = True,
    embed_content_arm: bool = True,
    embed_questions_arm: bool = True,
) -> Tuple[RunConfig, ProvenanceTree]:
    lawunit_cfg, lawunit_prov = resolve_lawunit_config(
        preset_name=preset_name, overrides=overrides
    )
    vector_cfg, vector_prov = resolve_vector_config(
        profile_names=profile_names,
        preset_name=preset_name,
        overrides=overrides,
        force=force,
        regenerate_questions=regenerate_questions,
        embed_content_arm=embed_content_arm,
        embed_questions_arm=embed_questions_arm,
    )
    graph_cfg, graph_prov = resolve_graph_config(
        embedding_profile_name=graph_embedding_profile_name,
        preset_name=preset_name,
        overrides=overrides,
    )

    run = RunConfig(
        lawunit=lawunit_cfg,
        vector=vector_cfg,
        graph=graph_cfg,
        shared=SharedConfig(),
    )

    prov: ProvenanceTree = {}
    prov.update(lawunit_prov)
    prov.update(vector_prov)
    prov.update(graph_prov)
    return run, prov