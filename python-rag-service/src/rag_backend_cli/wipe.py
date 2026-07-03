"""Wipe commands -- the destructive-operations driving adapter.
"""
import typer

from rag_backend.service_layer.operations.wipe.invoke import (
    submit_wipe_all,
    submit_wipe_neo4j,
    submit_wipe_postgres,
    submit_wipe_qdrant,
)
from rag_backend_cli.composition import run_with_deps

app = typer.Typer(help="Danger zone: wipe databases and collections.")


@app.command("postgres")
def wipe_postgres():
    """DANGER: drop and recreate every Postgres table."""
    typer.confirm("Wipe ALL Postgres tables?", abort=True)

    async def _body(deps):
        outcome = await submit_wipe_postgres(schema=deps.relational_schema)
        if outcome.succeeded:
            typer.secho("[OK] Postgres wiped and reset.", fg=typer.colors.GREEN)
        else:
            typer.secho(
                f"[FAIL] Postgres wipe failed: {outcome.error}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    run_with_deps(_body)


@app.command("qdrant")
def wipe_qdrant():
    typer.confirm(
        "Wipe ALL rag_backend Qdrant collections and every cache record?",
        abort=True,
    )

    async def _body(deps):
        outcome = await submit_wipe_qdrant(
            uow_factory=deps.uow_factory,
            vector_store=deps.vector_store,
            collection_prefix=deps.collection_prefix,
        )
        typer.secho(
            f"[OK] Qdrant wiped: {outcome.deleted_record_count} cache "
            f"records, {len(outcome.deleted_collections)} collections "
            f"deleted.",
            fg=typer.colors.GREEN,
        )
        if outcome.failed_collections:
            typer.secho(
                f"[WARN] {len(outcome.failed_collections)} collection "
                f"deletions failed: {', '.join(outcome.failed_collections)}",
                fg=typer.colors.YELLOW,
            )

    run_with_deps(_body)


@app.command("neo4j")
def wipe_neo4j():
    typer.confirm("Wipe ALL Neo4j nodes?", abort=True)

    async def _body(deps):
        outcome = await submit_wipe_neo4j(graph_repository=deps.graph_repository)
        if outcome.succeeded:
            typer.secho("[OK] Neo4j wiped.", fg=typer.colors.GREEN)
        else:
            typer.secho(
                f"[FAIL] Neo4j wipe failed: {outcome.error}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)

    run_with_deps(_body)


@app.command("all")
def wipe_all():
    typer.confirm("Wipe ALL databases (Postgres + Qdrant + Neo4j)?", abort=True)

    async def _body(deps):
        outcome = await submit_wipe_all(
            schema=deps.relational_schema,
            uow_factory=deps.uow_factory,
            vector_store=deps.vector_store,
            collection_prefix=deps.collection_prefix,
            graph_repository=deps.graph_repository,
        )

        if outcome.postgres.succeeded:
            typer.secho(" - Postgres wiped.", fg=typer.colors.GREEN)
        else:
            typer.secho(
                f" - Postgres FAILED: {outcome.postgres.error}",
                fg=typer.colors.RED,
            )

        typer.secho(
            f" - Qdrant: {len(outcome.qdrant.deleted_collections)} "
            f"collections, {outcome.qdrant.deleted_record_count} cache "
            f"records deleted.",
            fg=typer.colors.GREEN,
        )
        if outcome.qdrant.failed_collections:
            typer.secho(
                f"   ({len(outcome.qdrant.failed_collections)} collection "
                f"deletions failed)",
                fg=typer.colors.YELLOW,
            )

        if outcome.neo4j.succeeded:
            typer.secho(" - Neo4j wiped.", fg=typer.colors.GREEN)
        else:
            typer.secho(
                f" - Neo4j FAILED: {outcome.neo4j.error}",
                fg=typer.colors.RED,
            )

        all_ok = (
            outcome.postgres.succeeded
            and outcome.neo4j.succeeded
            and not outcome.qdrant.failed_collections
        )
        if all_ok:
            typer.secho("[OK] All databases wiped.", fg=typer.colors.GREEN)
        else:
            typer.secho(
                "[WARN] Wipe completed with per-store failures (above).",
                fg=typer.colors.YELLOW,
            )

    run_with_deps(_body)