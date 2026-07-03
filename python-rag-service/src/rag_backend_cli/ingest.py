"""Ingestion commands -- the ingestion driving adapter."""
import asyncio
from typing import List, Optional, Tuple

import typer

from rag_backend.config.catalog.profiles import (
    UnknownProfileError,
    available_profiles,
)
from rag_backend.core.models.run_config import (
    GraphConfig,
    LawunitConfig,
    RunConfig,
    SharedConfig,
    VectorConfig,
)
from rag_backend.resolution import (
    ProvenanceTree,
    resolve_graph_config,
    resolve_lawunit_config,
    resolve_run_config,
    resolve_vector_config,
)
from rag_backend.service_layer.orchestrators.ingestion.invoke import (
    submit_full_ingest,
    submit_graph_ingest,
    submit_lawunit_ingest,
    submit_vector_ingest,
)
from rag_backend_cli.explain import _print_explain
from rag_backend_cli.set_overrides import parse_set_overrides

app = typer.Typer(help="Trigger data ingestion against the anchored corpus.")

# Kind-2 default: the profile suite a command runs with when the user
# names none. Its one home is this signature-level constant (P-1).
_DEFAULT_PROFILE_NAMES: List[str] = ["generic_dense"]


# =============================================================================
# CLI composition glue
# =============================================================================


def _parse_overrides(set_pairs: Optional[List[str]]) -> dict:
    try:
        return parse_set_overrides(set_pairs or [])
    except ValueError as e:
        typer.secho(f"[CONFIG] Invalid --set: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)


def _resolve_run(
    profile_names: Optional[List[str]],
    preset: Optional[str],
    set_pairs: Optional[List[str]],
    graph_profile: Optional[str],
    force: bool,
    regenerate_questions: bool = True,
    embed_content_arm: bool = True,
    embed_questions_arm: bool = True,
) -> Tuple[RunConfig, ProvenanceTree]:
    overrides = _parse_overrides(set_pairs)
    try:
        return resolve_run_config(
            profile_names=profile_names or _DEFAULT_PROFILE_NAMES,
            preset_name=preset,
            overrides=overrides,
            graph_embedding_profile_name=graph_profile,
            force=force,
            regenerate_questions=regenerate_questions,
            embed_content_arm=embed_content_arm,
            embed_questions_arm=embed_questions_arm,
        )
    except (UnknownProfileError, ValueError) as e:
        typer.secho(f"[CONFIG] {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)


def _run(coro, label: str) -> None:
    try:
        asyncio.run(coro)
        typer.secho(f"[OK] {label} complete.", fg=typer.colors.GREEN)
    except KeyboardInterrupt:
        typer.secho(f"[ABORT] {label} interrupted.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=130)
    except Exception as e:  # noqa: BLE001
        typer.secho(f"[FAIL] {label}: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


# =============================================================================
# Commands
# =============================================================================


@app.command("all")
def ingest_all(
    profiles: Optional[List[str]] = typer.Option(
        None, "--profiles", "-p",
        help=(
            "Catalog profile names to embed with (e.g. -p colbert -p bm25). "
            f"Available: {', '.join(available_profiles())}. "
            f"Default: {', '.join(_DEFAULT_PROFILE_NAMES)}."
        ),
    ),
    graph_profile: Optional[str] = typer.Option(
        None, "--graph-profile",
        help=(
            "Catalog profile name for graph-stage concept-resolution "
            "embedding. Must be dense. Default: 'generic_dense'."
        ),
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset",
        help="Named preset from presets.yaml.",
    ),
    set_: Optional[List[str]] = typer.Option(
        None, "--set",
        help=(
            "Explicit slot override, KEY=VALUE, repeatable. Wins over "
            "--preset. Slot namespaces: vector, graph, lawunit, "
            "quote, profiles. Example: --set quote.llm.temperature=0.7."
        ),
    ),
    force: bool = typer.Option(
        False, "--force",
        help="Bypass per-arm cache elision; re-run every arm.",
    ),
    explain: bool = typer.Option(
        False, "--explain",
        help="Print the resolved config with provenance, then exit. Do not submit.",
    ),
):
    run, prov = _resolve_run(
        profiles, preset, set_, graph_profile, force=force,
    )
    if explain:
        _print_explain(run, prov)
        return
    typer.secho(
        f"Submitting full ingest: profiles={run.vector.profile_names}",
        fg=typer.colors.CYAN,
    )
    _run(submit_full_ingest(run), "Full ingestion")


@app.command("postgres")
def ingest_postgres(
    explain: bool = typer.Option(
        False, "--explain",
        help="Print the resolved config with provenance, then exit. Do not submit.",
    ),
):
    lawunit_config, prov = resolve_lawunit_config()
    if explain:
        # Print only lawunit-namespaced provenance.
        # _print_explain expects a RunConfig; build a minimal one for the lookup.
        synthetic = RunConfig(
            lawunit=lawunit_config,
            vector=VectorConfig(
                profiles=[], profile_names=[], quote_config=__import__(
                    "rag_backend.core.models.inference.task_configs",
                    fromlist=["QuOTEConfig"],
                ).QuOTEConfig(),
            ),
            graph=GraphConfig(
                embedding_profile=__import__(
                    "rag_backend.resolution", fromlist=["resolve_profile"],
                ).resolve_profile("generic_dense"),
            ),
        )
        _print_explain(synthetic, prov, scope="lawunit")
        return

    typer.secho("Submitting Postgres ingest...", fg=typer.colors.CYAN)

    async def _body() -> None:
        version_hash, unit_ids = await submit_lawunit_ingest(lawunit_config)
        typer.secho(
            f"[OK] Postgres ingest complete. "
            f"{len(unit_ids)} units committed, corpus version "
            f"{version_hash[:12]}.",
            fg=typer.colors.GREEN,
        )

    try:
        asyncio.run(_body())
    except KeyboardInterrupt:
        typer.secho("[ABORT] Postgres ingest interrupted.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=130)
    except Exception as e:  # noqa: BLE001
        typer.secho(f"[FAIL] Postgres ingest: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@app.command("vector")
def ingest_vector(
    version_hash: str = typer.Argument(
        ...,
        help=(
            "Corpus version hash the units belong to (printed by "
            "`ingest postgres`)."
        ),
    ),
    unit_ids: List[str] = typer.Argument(..., help="LawUnit IDs (e.g. art_5)."),
    profiles: Optional[List[str]] = typer.Option(
        None, "--profiles", "-p",
        help=(
            f"Catalog profile names. Available: "
            f"{', '.join(available_profiles())}. "
            f"Default: {', '.join(_DEFAULT_PROFILE_NAMES)}."
        ),
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Named preset from presets.yaml.",
    ),
    set_: Optional[List[str]] = typer.Option(
        None, "--set",
        help="Explicit slot override, KEY=VALUE, repeatable.",
    ),
    regenerate_questions: bool = typer.Option(
        True, "--regen-questions/--no-regen-questions",
        help="(Re)generate hypothetical questions via QuOTE and write to Postgres.",
    ),
    embed_content: bool = typer.Option(
        True, "--embed-content/--no-embed-content",
        help="Embed unit content and upsert content-points.",
    ),
    embed_questions: bool = typer.Option(
        True, "--embed-questions/--no-embed-questions",
        help="Embed hypothetical questions and upsert question-points.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Bypass per-arm cache elision.",
    ),
    explain: bool = typer.Option(
        False, "--explain",
        help="Print the resolved config with provenance, then exit. Do not submit.",
    ),
):
    overrides = _parse_overrides(set_)
    try:
        vector_config, prov = resolve_vector_config(
            profile_names=profiles or _DEFAULT_PROFILE_NAMES,
            preset_name=preset,
            overrides=overrides,
            force=force,
            regenerate_questions=regenerate_questions,
            embed_content_arm=embed_content,
            embed_questions_arm=embed_questions,
        )
    except (UnknownProfileError, ValueError) as e:
        typer.secho(f"[CONFIG] {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    if explain:
        # Build a minimal RunConfig synthesizer for the explain lookup.
        synthetic = RunConfig(
            lawunit=LawunitConfig(),
            vector=vector_config,
            graph=GraphConfig(
                embedding_profile=vector_config.profiles[0]
                if vector_config.profiles
                else None,
            ),
        )
        _print_explain(synthetic, prov, scope="vector")
        return

    shared = SharedConfig(version_hash=version_hash)
    typer.secho(
        f"Submitting vector workflow: {len(unit_ids)} units, "
        f"profiles={vector_config.profile_names}",
        fg=typer.colors.CYAN,
    )
    _run(
        submit_vector_ingest(vector_config, list(unit_ids), shared),
        "Vector workflow",
    )


@app.command("graph")
def ingest_graph_cmd(
    version_hash: str = typer.Argument(
        ...,
        help=(
            "Corpus version hash the units belong to (printed by "
            "`ingest postgres`). Stamped onto LawUnit nodes."
        ),
    ),
    unit_ids: List[str] = typer.Argument(..., help="LawUnit IDs (e.g. art_5)."),
    graph_profile: Optional[str] = typer.Option(
        None, "--graph-profile",
        help=(
            "Catalog profile name for concept-resolution embedding. "
            "Must be dense. Default: 'generic_dense'."
        ),
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset",
        help="Named preset from presets.yaml (clustering / NER displacement).",
    ),
    set_: Optional[List[str]] = typer.Option(
        None, "--set",
        help=(
            "Explicit slot override, KEY=VALUE, repeatable. Slot "
            "namespaces: graph.embedding_profile, graph.clustering, "
            "graph.ner. Example: --set graph.clustering.min_cluster_size=3."
        ),
    ),
    explain: bool = typer.Option(
        False, "--explain",
        help="Print the resolved config with provenance, then exit. Do not submit.",
    ),
):
    overrides = _parse_overrides(set_)
    try:
        graph_config, prov = resolve_graph_config(
            embedding_profile_name=graph_profile,
            preset_name=preset,
            overrides=overrides,
        )
    except (UnknownProfileError, ValueError) as e:
        typer.secho(f"[CONFIG] {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    if explain:
        from rag_backend.core.models.inference.task_configs import QuOTEConfig
        synthetic = RunConfig(
            lawunit=LawunitConfig(),
            vector=VectorConfig(
                profiles=[], profile_names=[], quote_config=QuOTEConfig(),
            ),
            graph=graph_config,
        )
        _print_explain(synthetic, prov, scope="graph")
        return

    shared = SharedConfig(version_hash=version_hash)
    typer.secho(
        f"Submitting graph workflow: {len(unit_ids)} units, "
        f"profile={graph_config.embedding_profile_name or '<unnamed>'}",
        fg=typer.colors.CYAN,
    )
    _run(
        submit_graph_ingest(graph_config, list(unit_ids), shared),
        "Graph workflow",
    )