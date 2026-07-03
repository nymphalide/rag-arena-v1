"""System inspection commands -- the diagnostics driving adapter.
"""
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from rag_backend.service_layer.operations.reconcile.invoke import submit_reconcile
from rag_backend.service_layer.operations.stats.invoke import submit_stats
from rag_backend_cli.composition import run_with_deps

app = typer.Typer(help="Check system health and statistics.")
console = Console()


def _fmt_timestamp(ts) -> str:
    """Render a nullable timestamp as 'YYYY-MM-DD HH:MM' or em-dash."""
    if ts is None:
        return "—"
    return ts.strftime("%Y-%m-%d %H:%M")


@app.command("stats")
def stats(
    summary: bool = typer.Option(
        False, "--summary",
        help="Show aggregate counts only, no per-record table.",
    ),
    check_sync: bool = typer.Option(
        False, "--check-sync",
        help=(
            "Per-record sync check: verify every Postgres unit appears "
            "in the cache record's Qdrant collection for every arm the "
            "record claims complete. Expensive: scrolls every relevant "
            "collection."
        ),
    ),
):

    async def _body(deps):
        report = await submit_stats(
            check_sync=check_sync,
            uow_factory=deps.uow_factory,
            vector_store=deps.vector_store,
            graph_repository=deps.graph_repository,
            collection_prefix=deps.collection_prefix,
        )

        console.print("[bold]--- Database Statistics ---[/bold]")

        if report.postgres_error:
            console.print(
                f"🐘 Postgres: [red]Unreachable ({report.postgres_error})[/red]"
            )
        else:
            console.print(
                f"🐘 Postgres LawUnits: [cyan]{report.pg_unit_count}[/cyan]"
            )

        if report.qdrant_error:
            console.print(
                f"🔵 Qdrant/cache: [red]Unreachable "
                f"({report.qdrant_error})[/red]"
            )
        else:
            console.print(
                f"📋 Cache records: "
                f"[cyan]{len(report.cache_record_summaries)}[/cyan] "
                f"({report.completed_record_count} completed)"
            )
            console.print(
                f"🔵 Qdrant collections: "
                f"[cyan]{report.qdrant_collection_count}[/cyan] "
                f"(total points: [cyan]{report.qdrant_total_points}[/cyan])"
            )

            if not summary and report.cache_record_summaries:
                table = Table(title="Cache records")
                table.add_column("Cache Key", style="magenta")
                table.add_column("Collection", style="blue")
                table.add_column("Status")
                table.add_column("Points", justify="right")
                table.add_column("Profiles")
                table.add_column("Content @")
                table.add_column("Q-gen @")
                table.add_column("Q-emb @")
                table.add_column("FailedRep", justify="right")
                if check_sync:
                    table.add_column("Sync")
                table.add_column("Last Used")

                for m in report.cache_record_summaries:
                    points = (
                        str(m.points_count)
                        if m.points_count is not None
                        else "—"
                    )
                    row = [
                        m.cache_key[:12] + "…",
                        m.collection_name,
                        m.status,
                        points,
                        ",".join(m.profile_names) if m.profile_names else "—",
                        _fmt_timestamp(m.content_embedded_at),
                        _fmt_timestamp(m.questions_generated_at),
                        _fmt_timestamp(m.questions_embedded_at),
                        str(m.failed_repair_count),
                    ]
                    if check_sync:
                        if m.sync_status == "synced":
                            row.append("[green]synced[/green]")
                        elif m.sync_status == "out_of_sync":
                            row.append("[yellow]out of sync[/yellow]")
                        else:
                            row.append("—")
                    row.append(_fmt_timestamp(m.last_used_at))
                    table.add_row(*row)
                console.print(table)

            if report.orphan_collection_names:
                console.print(
                    f"[yellow]⚠ Orphan collections (in Qdrant, no cache "
                    f"record): {len(report.orphan_collection_names)}[/yellow]"
                )
                for o in report.orphan_collection_names:
                    console.print(f"  [yellow]- {o}[/yellow]")
                console.print("[dim]Run `gc evict` to clean up.[/dim]")

        if report.neo4j_error:
            console.print(
                f"🕸️ Neo4j: [red]Unreachable ({report.neo4j_error})[/red]"
            )
        else:
            console.print(
                f"🕸️ Neo4j nodes: [cyan]{report.neo4j_node_count}[/cyan]"
            )

    run_with_deps(_body)


@app.command("reconcile")
def reconcile(
    cache_key: Optional[str] = typer.Option(
        None, "--cache-key",
        help=(
            "Cache record to reconcile against. Defaults to the most "
            "recently used record."
        ),
    ),
    auto_fix: bool = typer.Option(
        False, "--fix",
        help="Repair drift by re-running the affected arms in place.",
    ),
    evict_instead: bool = typer.Option(
        False, "--evict-instead",
        help=(
            "Drop the cache record and its Qdrant collection instead "
            "of repairing. Use when drift is large or "
            "failed_repair_count shows the record is not making "
            "progress."
        ),
    ),
):
    if auto_fix and evict_instead:
        console.print(
            "[red]--fix and --evict-instead are mutually exclusive.[/red]"
        )
        raise typer.Exit(code=2)

    async def _body(deps):
        console.print("[bold]🔍 Reconciling...[/bold]")
        report = await submit_reconcile(
            cache_key=cache_key,
            auto_fix=auto_fix,
            evict_instead=evict_instead,
            uow_factory=deps.uow_factory,
            vector_store=deps.vector_store,
            graph_repository=deps.graph_repository,
        )

        if report.not_found:
            if report.cache_key:
                console.print(
                    f"[red]No cache record with cache_key="
                    f"{report.cache_key}[/red]"
                )
                raise typer.Exit(code=1)
            console.print(
                "[yellow]No cache records exist; nothing to "
                "reconcile.[/yellow]"
            )
            return

        # Record-level diagnostics.
        console.print(
            f"📋 Record [magenta]{report.cache_key[:12]}…[/magenta]  "
            f"status: [cyan]{report.record_status}[/cyan]  "
            f"failed_repair_count: [cyan]{report.failed_repair_count}[/cyan]"
        )
        console.print(
            f"   content @ {_fmt_timestamp(report.content_embedded_at)}   "
            f"q-gen @ {_fmt_timestamp(report.questions_generated_at)}   "
            f"q-emb @ {_fmt_timestamp(report.questions_embedded_at)}"
        )
        console.print(
            f"🐘 Postgres source of truth: "
            f"[cyan]{report.pg_unit_count}[/cyan] units"
        )

        if report.qdrant_collection_absent:
            console.print(
                f"[red]Record references '{report.collection_name}' but "
                f"the collection does not exist in Qdrant.[/red]"
            )

        # Drift verdict.
        if report.synced and not report.missing_in_neo4j:
            console.print("[green]✅ System is synced. No drift.[/green]")
        else:
            if report.missing_content_in_qdrant:
                console.print(
                    f"[yellow]⚠️  Qdrant content arm missing "
                    f"{len(report.missing_content_in_qdrant)} units.[/yellow]"
                )
            if report.missing_questions_in_qdrant:
                console.print(
                    f"[yellow]⚠️  Qdrant question arm missing "
                    f"{len(report.missing_questions_in_qdrant)} units.[/yellow]"
                )
            if report.missing_in_neo4j:
                console.print(
                    f"[yellow]⚠️  Neo4j missing "
                    f"{len(report.missing_in_neo4j)} units.[/yellow]"
                )

        # Remediation outcome.
        if report.repair_unavailable_reason:
            console.print(
                f"[red]{report.repair_unavailable_reason}[/red]"
            )

        if report.eviction_attempted and report.eviction is not None:
            ev = report.eviction
            if ev.deleted_record:
                console.print("[green]✅ Cache record evicted.[/green]")
            else:
                console.print(
                    "[yellow]Cache record not found (already gone?).[/yellow]"
                )
            if ev.deleted_collection:
                console.print("[green]✅ Qdrant collection deleted.[/green]")
            elif ev.collection_delete_error:
                console.print(
                    f"[red]Qdrant collection deletion failed: "
                    f"{ev.collection_delete_error}[/red]"
                )

        if report.repair_attempted:
            if report.vector_repair_succeeded:
                console.print("[green]✅ Vector repair complete.[/green]")
            elif report.missing_content_in_qdrant or report.missing_questions_in_qdrant:
                console.print("[red]Vector repair failed (logged).[/red]")

        if report.graph_repair_succeeded:
            console.print("[green]✅ Graph recovery complete.[/green]")
        elif (
            report.missing_in_neo4j
            and (auto_fix or evict_instead)
            and not report.repair_unavailable_reason
        ):
            console.print("[red]Graph recovery failed (logged).[/red]")

        if not auto_fix and not evict_instead and (
            not report.synced or report.missing_in_neo4j
        ):
            console.print(
                "[dim]💡 Run with --fix to repair in place, or "
                "--evict-instead to drop and rebuild later.[/dim]"
            )

    run_with_deps(_body)