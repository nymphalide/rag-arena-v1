"""Generation commands -- the generation driving adapter.
"""
from __future__ import annotations

import asyncio
from typing import List, Optional

import typer

from rag_backend.config.catalog.generators import (
    UnknownGeneratorError,
    available_generators,
)
from rag_backend.core.rag.generation.exceptions import SourceRunCardNotFoundError
from rag_backend.core.rag.generation.types import GenerationResult
from rag_backend.resolution.generation_config import resolve_generation_config
from rag_backend.service_layer.orchestrators.generation.invoke import submit_generate
from rag_backend_cli.explain import _print_explain
from rag_backend_cli.set_overrides import parse_set_overrides


# =============================================================================
# Helpers (CLI-local)
# =============================================================================


def _parse_overrides(set_pairs: Optional[List[str]]) -> dict:
    try:
        return parse_set_overrides(set_pairs or [])
    except ValueError as e:
        typer.secho(f"[CONFIG] Invalid --set: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)


def _render_result(
    result: GenerationResult,
    workflow_id: str,
    show_prompt: bool,
    json_output: bool,
) -> None:
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
        return

    typer.secho(f"workflow_id: {workflow_id}", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"source_run_card: {result.source_run_card_workflow_id}")
    typer.echo(f"generator: {result.profile_name}")
    typer.echo(f"latency_ms: {result.latency_ms}")
    typer.echo(f"chunks fed: {len(result.chunks_with_neighbours)}")
    typer.echo(f"prompt length: {len(result.prompt_snapshot)} chars")
    typer.echo("")
    typer.secho("response:", fg=typer.colors.CYAN)
    typer.echo(result.response)

    if show_prompt:
        typer.echo("")
        typer.secho("prompt_snapshot:", fg=typer.colors.CYAN)
        typer.echo(result.prompt_snapshot)


# =============================================================================
# Command registration
# =============================================================================


def register(app: typer.Typer) -> None:
    """Attach the generation commands to the supplied Typer app.
    """

    # =========================================================================
    # list-generators -- pure catalog, no async
    # =========================================================================

    @app.command("list-generators")
    def list_generators_cmd() -> None:
        """List the catalog of named generators."""
        for name in available_generators():
            typer.echo(name)

    # =========================================================================
    # generate -- pure producer; one workflow id in, one out
    # =========================================================================

    @app.command("generate")
    def search_generate(
        workflow_id: str = typer.Argument(
            ...,
            help=(
                "The source ``retrieve_*`` workflow id whose RunCard "
                "seeds this generation. Copy verbatim from a prior "
                "`search query` run."
            ),
        ),
        generator: str = typer.Option(
            ..., "--generator",
            help=(
                "Catalog key from `search list-generators` "
                "(e.g. llama3_1_8b_ollama_deterministic)."
            ),
        ),
        preset: Optional[str] = typer.Option(
            None, "--preset", help="Named preset from presets.yaml.",
        ),
        set_: Optional[List[str]] = typer.Option(
            None, "--set",
            help=(
                "Explicit override, KEY=VALUE, repeatable. Valid keys: "
                "chunk_count, context_spec.<field>, "
                "context_spec.max_depth_per_edge.<edge>, "
                "profile.<field> (except 'type')."
            ),
        ),
        explain: bool = typer.Option(
            False, "--explain",
            help="Print the resolved config with provenance, then exit. Do not submit.",
        ),
        show_prompt: bool = typer.Option(
            False, "--show-prompt",
            help=(
                "Print the assembled prompt under the response. "
                "Useful for inspecting the structural-context expansion."
            ),
        ),
        json_output: bool = typer.Option(
            False, "--json",
            help="Emit the full GenerationResult as JSON on stdout.",
        ),
    ):
        overrides = _parse_overrides(set_)

        async def _body() -> None:
            # 1. Resolve the generation config.
            try:
                cfg, prov = resolve_generation_config(
                    source_run_card_workflow_id=workflow_id,
                    generator_name=generator,
                    preset_name=preset,
                    overrides=overrides,
                )
            except (UnknownGeneratorError, ValueError) as e:
                typer.secho(f"[CONFIG] {e}", fg=typer.colors.RED)
                raise typer.Exit(code=2)

            if explain:
                _print_explain(cfg, prov, scope="generation")
                return

            # 2. Submit and await the worker.
            try:
                wf_id, result = await submit_generate(cfg)
            except SourceRunCardNotFoundError as e:
                typer.secho(f"[FAIL] {e}", fg=typer.colors.RED)
                raise typer.Exit(code=2)
            except KeyboardInterrupt:
                typer.secho(
                    "[ABORT] Generation interrupted.",
                    fg=typer.colors.YELLOW,
                )
                raise typer.Exit(code=130)
            except Exception as e:  # noqa: BLE001
                typer.secho(f"[FAIL] Generation: {e}", fg=typer.colors.RED)
                raise typer.Exit(code=1)

            _render_result(
                result,
                wf_id,
                show_prompt=show_prompt,
                json_output=json_output,
            )

        try:
            asyncio.run(_body())
        except KeyboardInterrupt:
            raise typer.Exit(code=130)
