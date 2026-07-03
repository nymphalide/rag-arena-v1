"""Garbage-collection commands -- the GC driving adapter.
"""
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from rag_backend.service_layer.operations.gc.invoke import GCPolicy, submit_gc
from rag_backend_cli.composition import run_with_deps

app = typer.Typer(
    help="Garbage-collect stale cache records and orphan Qdrant collections."
)
console = Console()


@app.command("evict")
def evict(
    older_than: Optional[int] = typer.Option(
        None, "--older-than",
        help="Evict cache records whose last_used_at is older than N days.",
    ),
    keep: Optional[int] = typer.Option(
        None, "--keep",
        help="Keep the N most recently used cache records; evict the rest.",
    ),
    require_synced: bool = typer.Option(
        False, "--require-synced",
        help=(
            "Evict cache records whose Qdrant collection has drifted from "
            "the record's per-arm claims. Expensive: scrolls every "
            "relevant Qdrant collection."
        ),
    ),
    apply: bool = typer.Option(
        False, "--apply", help="Actually delete (default is dry-run).",
    ),
):

    async def _body(deps):
        report = await submit_gc(
            policy=GCPolicy(
                max_age_days=older_than,
                keep_n=keep,
                require_synced=require_synced,
            ),
            dry_run=not apply,
            uow_factory=deps.uow_factory,
            vector_store=deps.vector_store,
            collection_prefix=deps.collection_prefix,
        )

        verb = "would delete" if report.dry_run else "deleted"
        if report.total_to_delete == 0:
            console.print("[green]Nothing to evict.[/green]")
            return

        console.print(
            f"[bold]GC {'dry-run' if report.dry_run else 'apply'}:[/bold] "
            f"{verb} {len(report.evicted_cache_keys)} cache records, "
            f"{report.total_to_delete} collections "
            f"({len(report.orphan_collections)} orphans)"
        )

        if report.evicted_cache_keys:
            table = Table(
                title="Cache records to evict"
                if report.dry_run
                else "Cache records evicted"
            )
            table.add_column("Cache Key", style="magenta")
            table.add_column("Collection", style="blue")
            table.add_column("Reason")
            for k, c, r in zip(
                report.evicted_cache_keys,
                report.evicted_collection_names,
                report.evicted_reasons,
            ):
                table.add_row(k[:12] + "...", c, r)
            console.print(table)

        if report.orphan_collections:
            console.print(f"[yellow]Orphan collections ({verb}):[/yellow]")
            for c in report.orphan_collections:
                console.print(f"  - {c}")

        if not report.dry_run:
            console.print(
                f"[green]Done. {report.deleted_record_count} cache "
                f"records, {report.deleted_collection_count} collections "
                f"deleted.[/green]"
            )
            if report.failed_collection_deletes:
                console.print(
                    f"[red]Failed to delete "
                    f"{len(report.failed_collection_deletes)} collections "
                    f"(logged).[/red]"
                )

    run_with_deps(_body)