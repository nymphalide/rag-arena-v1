"""Search commands -- the retrieval driving adapter.
"""
from __future__ import annotations

import asyncio
from typing import List, Optional

import typer

from rag_backend.config.catalog.rerankers import (
    UnknownRerankerError,
    available_rerankers,
)
from rag_backend.config.catalog.retrieval_recipes import (
    UnknownRecipeError,
    available_recipes,
)
from rag_backend.core.models.retrieval_config import CrossCardMetricsConfig
from rag_backend.core.ports.relational import UnitOfWorkPort
from rag_backend.core.rag.retrieval.exceptions import (
    CacheKeyDriftError,
    DuplicateWorkflowIdsError,
    QueryDriftError,
)
from rag_backend.core.rag.retrieval.types import RunCard
from rag_backend.resolution.retrieval_config import resolve_retrieval_config
from rag_backend.service_layer.orchestrators.retrieval.invoke import (
    submit_compute_cross_metrics,
    submit_retrieve,
)
from rag_backend_cli.explain import _print_explain
from rag_backend_cli.composition import CliDeps, run_with_deps
from rag_backend_cli.set_overrides import parse_set_overrides

app = typer.Typer(help="Query the retrieval engine; compare runs by workflow id.")


# Minimum --cache-key prefix length. Matches ``derive_collection_name``'s
# 12-char cache-key truncation: any shorter prefix is structurally
# ambiguous, so the CLI refuses early with a clear message.
_CACHE_KEY_MIN_PREFIX = 12


# =============================================================================
# Helpers (CLI-local: parse overrides, resolve cache-key prefix, render card)
# =============================================================================


def _parse_overrides(set_pairs: Optional[List[str]]) -> dict:
    try:
        return parse_set_overrides(set_pairs or [])
    except ValueError as e:
        typer.secho(f"[CONFIG] Invalid --set: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=2)


async def _resolve_cache_key_prefix(uow: UnitOfWorkPort, prefix: str) -> str:
    if len(prefix) < _CACHE_KEY_MIN_PREFIX:
        typer.secho(
            f"[CACHE-KEY] --cache-key prefix must be at least "
            f"{_CACHE_KEY_MIN_PREFIX} characters; got {len(prefix)}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    records = await uow.cache_records.list_all()
    matches = [r for r in records if r.cache_key.startswith(prefix)]
    if not matches:
        typer.secho(
            f"[CACHE-KEY] No cache_key starts with {prefix!r}. "
            f"Run `search list-cache-keys` to see available keys.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    if len(matches) > 1:
        joined = ", ".join(r.cache_key[:_CACHE_KEY_MIN_PREFIX] for r in matches)
        typer.secho(
            f"[CACHE-KEY] Prefix {prefix!r} is ambiguous: matches "
            f"{len(matches)} records ({joined}). Use a longer prefix.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    return matches[0].cache_key


def _render_card(card: RunCard, workflow_id: str, json_output: bool) -> None:
    if json_output:
        typer.echo(card.model_dump_json(indent=2))
        return

    typer.secho(f"workflow_id: {workflow_id}", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"recipe: {card.recipe_snapshot.recipe_name}")
    typer.echo(f"top_k: {len(card.chunks)} / top_n: {card.recipe_snapshot.top_n}")
    if card.reranker_snapshot is not None:
        typer.echo(f"reranker: {card.reranker_snapshot.model}")
    else:
        typer.echo("reranker: <none>")
    typer.echo("")
    typer.secho("results:", fg=typer.colors.CYAN)
    for i, chunk in enumerate(card.chunks, start=1):
        preview = chunk.content.replace("\n", " ")
        provenance_tag = ""
        if card.fusion_provenance is not None:
            contribs = card.fusion_provenance.per_chunk_contributions.get(
                chunk.unit_id, ()
            )
            if contribs:
                provenance_tag = "  " + " ".join(
                    f"<{c.arm}:r={c.rank}>" for c in contribs
                )
        typer.echo(
            f"  {i:2d}. [{chunk.score:.4f}] {chunk.unit_id}{provenance_tag}  {preview}"
        )

    m = card.metrics
    if any(v is not None for v in (
        m.reciprocal_rank, m.hit_at_k, m.top_1_judge_score, m.target_judge_score,
    )):
        typer.echo("")
        typer.secho("metrics:", fg=typer.colors.CYAN)
        if m.reciprocal_rank is not None:
            typer.echo(f"  reciprocal_rank:    {m.reciprocal_rank:.4f}")
        if m.hit_at_k is not None:
            typer.echo(f"  hit_at_k:           {m.hit_at_k}")
        if m.top_1_judge_score is not None:
            typer.echo(f"  top_1_judge_score:  {m.top_1_judge_score:.4f}")
        if m.target_judge_score is not None:
            typer.echo(f"  target_judge_score: {m.target_judge_score:.4f}")


# =============================================================================
# Catalog commands -- pure, no async, no DBOS, no container
# =============================================================================


@app.command("list-recipes")
def list_recipes_cmd() -> None:
    for name in sorted(available_recipes()):
        typer.echo(name)


@app.command("list-rerankers")
def list_rerankers_cmd() -> None:
    for name in sorted(available_rerankers()):
        typer.echo(name)


# =============================================================================
# list-cache-keys -- producer-with-deps; Postgres-side enumeration
# =============================================================================


@app.command("list-cache-keys")
def list_cache_keys_cmd() -> None:

    async def _body(deps: CliDeps) -> None:
        async with await deps.uow_factory() as uow:
            records = await uow.cache_records.list_all()

        if not records:
            typer.echo("(no cache records)")
            return

        typer.secho(
            f"{'cache_key':<14} {'status':<11} {'corpus':<14} "
            f"{'units':>6}  last_used",
            bold=True,
        )
        for r in sorted(records, key=lambda x: x.last_used_at, reverse=True):
            typer.echo(
                f"{r.cache_key[:12]:<14} {r.status.value:<11} "
                f"{r.corpus_version[:12]:<14} "
                f"{(r.unit_count or 0):>6d}  "
                f"{r.last_used_at.isoformat(timespec='seconds')}"
            )

    run_with_deps(_body)


# =============================================================================
# query -- the main retrieval submission
# =============================================================================


@app.command("query")
def search_query(
    prompt: str = typer.Argument(..., help="The natural-language query."),
    recipe: str = typer.Option(
        ..., "--recipe",
        help=(
            "Catalog key from `search list-recipes` "
            "(e.g. dense_late_chunking_bge)."
        ),
    ),
    cache_key: str = typer.Option(
        ..., "--cache-key",
        help=(
            "Cache-key prefix selecting the ingested collection. "
            f"Minimum {_CACHE_KEY_MIN_PREFIX} characters; "
            "`search list-cache-keys` shows available keys."
        ),
    ),
    target: Optional[str] = typer.Option(
        None, "--target",
        help="Optional LawUnit id. Triggers a label write on completion.",
    ),
    rerank_with: Optional[str] = typer.Option(
        None, "--rerank-with",
        help=(
            "Catalog key from `search list-rerankers`. Absent disables "
            "reranking."
        ),
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Named preset from presets.yaml.",
    ),
    set_: Optional[List[str]] = typer.Option(
        None, "--set",
        help="Explicit slot override, KEY=VALUE, repeatable.",
    ),
    no_judge: bool = typer.Option(
        False, "--no-judge",
        help=(
            "Disable per-card judge scoring. Sugar for "
            "--set per_card_metrics.compute_judge_scores=false."
        ),
    ),
    explain: bool = typer.Option(
        False, "--explain",
        help="Print the resolved config with provenance, then exit. Do not submit.",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Emit the full RunCard as JSON on stdout.",
    ),
):
    overrides = _parse_overrides(set_)
    if no_judge:
        pcm = overrides.setdefault("per_card_metrics", {})
        if not isinstance(pcm, dict):
            typer.secho(
                "[CONFIG] --no-judge conflicts with an explicit "
                "--set per_card_metrics=... value.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=2)
        pcm["compute_judge_scores"] = False

    async def _body(deps: CliDeps) -> None:
        # 1. Resolve --cache-key PREFIX against Postgres.
        async with await deps.uow_factory() as uow:
            resolved_cache_key = await _resolve_cache_key_prefix(uow, cache_key)

        # 2. Resolve the retrieval config.
        try:
            cfg, prov = resolve_retrieval_config(
                recipe_name=recipe,
                cache_key=resolved_cache_key,
                reranker_name=rerank_with,
                preset_name=preset,
                overrides=overrides,
            )
        except (UnknownRecipeError, UnknownRerankerError, ValueError) as e:
            typer.secho(f"[CONFIG] {e}", fg=typer.colors.RED)
            raise typer.Exit(code=2)

        if explain:
            _print_explain(cfg, prov, scope="retrieval")
            return

        # 3. Submit and await the worker.
        try:
            workflow_id, card = await submit_retrieve(
                cfg, query=prompt, target_unit_id=target,
            )
        except KeyboardInterrupt:
            typer.secho("[ABORT] Retrieval interrupted.", fg=typer.colors.YELLOW)
            raise typer.Exit(code=130)
        except Exception as e:  # noqa: BLE001
            typer.secho(f"[FAIL] Retrieval: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)

        _render_card(card, workflow_id, json_output=json_output)

    run_with_deps(_body)


# =============================================================================
# compare -- pure producer; workflow ids verbatim
# =============================================================================


@app.command("compare")
def search_compare(
    workflow_ids: List[str] = typer.Argument(
        ...,
        help=(
            "Two or more workflow ids from prior `search query` runs. "
            "Copy-paste verbatim; no prefix matching."
        ),
    ),
    rbo_p: float = typer.Option(
        0.9, "--rbo-p",
        help="Persistence parameter for Rank-Biased Overlap (Webber et al. 2010).",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Emit the cross-card metrics as JSON.",
    ),
):
    """Compute cross-card metrics over a set of completed retrieve_* runs."""
    if len(workflow_ids) < 2:
        typer.secho(
            "[COMPARE] need at least two workflow ids to compare.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    cross_config = CrossCardMetricsConfig(rbo_p=rbo_p)

    async def _body() -> None:
        try:
            wf_id, metrics = await submit_compute_cross_metrics(
                list(workflow_ids), cross_config,
            )
        except (
            DuplicateWorkflowIdsError,
            CacheKeyDriftError,
            QueryDriftError,
        ) as e:
            typer.secho(f"[COMPARE] {e}", fg=typer.colors.RED)
            raise typer.Exit(code=2)
        except KeyboardInterrupt:
            typer.secho("[ABORT] Compare interrupted.", fg=typer.colors.YELLOW)
            raise typer.Exit(code=130)
        except Exception as e:  # noqa: BLE001
            typer.secho(f"[FAIL] Compare: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)

        if json_output:
            typer.echo(metrics.model_dump_json(indent=2))
            return

        # Letter labels in input order. Uniformity validators guarantee
        # that query and cache_key are constant across summaries, so they
        # hoist to the header rather than repeating per row.
        id_to_label = {wf: chr(ord("A") + i) for i, wf in enumerate(workflow_ids)}
        head_summary = metrics.summaries[workflow_ids[0]]
        recipe_col_w = max(
            len(metrics.summaries[wf].recipe_name) for wf in workflow_ids
        )

        typer.secho(
            f"compute_cross_metrics workflow_id: {wf_id}",
            fg=typer.colors.CYAN, bold=True,
        )

        typer.echo("")
        typer.secho("runs:", fg=typer.colors.CYAN)
        for wf in workflow_ids:
            summary = metrics.summaries[wf]
            typer.echo(
                f"  {id_to_label[wf]}  "
                f"{summary.recipe_name.ljust(recipe_col_w)}   "
                f"wf: {wf[:12]}…"
            )

        typer.echo("")
        typer.echo(f"{'query:':<12}{head_summary.query}")
        typer.echo(f"{'cache_key:':<12}{head_summary.cache_key[:12]}…")

        typer.echo("")
        typer.secho("pairwise RBO:", fg=typer.colors.CYAN)
        labeled_pairs = sorted(
            (id_to_label[a], id_to_label[b], rbo)
            for (a, b), rbo in metrics.pairwise_rbo.items()
        )
        for la, lb, rbo in labeled_pairs:
            typer.echo(f"  {la} ↔ {lb}  {rbo:.4f}")

        typer.echo("")
        if metrics.best_card_by_top_1_judge is not None:
            winner_id = metrics.best_card_by_top_1_judge
            winner = metrics.summaries[winner_id]
            typer.secho(
                f"best_card_by_top_1_judge: {id_to_label[winner_id]} "
                f"({winner.recipe_name})",
                fg=typer.colors.GREEN, bold=True,
            )
        else:
            typer.echo(
                "best_card_by_top_1_judge: <none> "
                "(no judge scores in compared cards)"
            )

    try:
        asyncio.run(_body())
    except KeyboardInterrupt:
        raise typer.Exit(code=130)


from rag_backend_cli.generate import register as _register_generate_commands  # noqa: E402

_register_generate_commands(app)