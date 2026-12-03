"""Deterministic structural evaluation CLI command (`codetrace eval`)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.panel import Panel
from rich.table import Table

from ...config import get_project_db_dir, get_user_config_path
from ...constants import CHROMA_SUBDIR, GRAPH_DB_FILENAME
from ..config_helpers import enable_offline_mode
from .chat_cmd import _validate_offline_config


def register(app: typer.Typer) -> None:
    """Register the ``eval`` command onto ``app``."""

    @app.command(name="eval")
    def run_eval(
        path: str = typer.Argument(".", help="Target indexed repository directory"),
        suite: str = typer.Option("", "--suite", "-s", help="Optional JSON or YAML eval suite file"),
        limit: int = typer.Option(5, "--limit", "-n", help="Max tasks when auto-generating from index"),
        output: str = typer.Option("", "--output", "-o", help="Write full JSON eval report to path"),
        offline: bool = typer.Option(False, "--offline", help="Run in strict air-gapped local Ollama mode"),
    ):
        """Run deterministic structural verification evals across indexed symbols."""
        from .. import main as main_mod

        console = main_mod.console
        if offline:
            enable_offline_mode()

        main_mod.print_banner()
        target_dir = main_mod.get_project_root(path)
        db_dir = get_project_db_dir(target_dir)
        if not db_dir.exists():
            console.print("[red]Error: Repository not indexed. Run 'codetrace index .' first.[/red]")
            raise typer.Exit(1)

        config_path = get_user_config_path()
        if offline and config_path.exists():
            _validate_offline_config(config_path, console=console)
        main_mod.ensure_config()
        if offline:
            _validate_offline_config(config_path, console=console)

        with console.status("[bold cyan]Loading index, graph, and agent runtime...", spinner="point"):
            from ...backend.vector_store import VectorStore, VectorStoreConfig
            from ...core.agents.retriever import AgentOrchestrator
            from ...core.database.sync_manager import SyncManager
            from ...core.eval_runner import (
                generate_auto_eval_suite,
                load_eval_suite,
                run_eval_suite,
            )
            from ...core.graph.builder import CodeGraph

            sync_manager = SyncManager(db_dir=str(db_dir))
            fast_mode = bool(sync_manager.get_metadata("fast_mode", False))
            vector_store = VectorStore(
                config=VectorStoreConfig(persist_dir=str(db_dir / CHROMA_SUBDIR), use_reranker=not fast_mode)
            )
            graph = CodeGraph()
            graph.db_path = db_dir / GRAPH_DB_FILENAME
            graph._init_db()
            graph.load_from_db()

            try:
                agent = AgentOrchestrator(vector_store, graph)
            except ValueError as exc:
                console.print(f"[red]Configuration Error: {exc}[/red]")
                raise typer.Exit(1)

        if suite.strip():
            suite_file = Path(suite.strip()).resolve()
            if not suite_file.is_file():
                console.print(f"[red]Error: Suite file not found: {suite_file}[/red]")
                raise typer.Exit(1)
            tasks = load_eval_suite(suite_file)
        else:
            tasks = generate_auto_eval_suite(graph, sync_manager, target_dir, limit=limit)

        if not tasks:
            console.print("[yellow]No eval tasks could be generated (index appears empty).[/yellow]")
            raise typer.Exit(1)

        console.print(
            f"[bold cyan]Running {len(tasks)} deterministic eval task(s)[/bold cyan] "
            f"[dim](provider={agent.provider}, model={agent.model})[/dim]\n"
        )

        with console.status("[bold cyan]Executing structural eval tasks...", spinner="dots") as status:
            def _on_done(res):
                mark = "PASS" if res.passed else "FAIL"
                status.update(
                    f"[bold cyan]Completed {res.id}[/bold cyan] [{mark}] "
                    f"cites={res.verified_citations}/{res.total_citations}"
                )

            summary = run_eval_suite(
                agent,
                graph,
                sync_manager,
                target_dir,
                tasks,
                on_task_done=_on_done,
            )

        table = Table(title="CodeTrace Structural Eval Results", border_style="cyan")
        table.add_column("Task ID", style="bold cyan")
        table.add_column("Category", style="dim")
        table.add_column("Status", justify="center")
        table.add_column("Citation Prec.", justify="right")
        table.add_column("Loop Stops", justify="right")
        table.add_column("Tokens", justify="right")
        table.add_column("Time", justify="right", style="dim")

        for r in summary.results:
            badge = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
            table.add_row(
                r.id,
                r.category,
                badge,
                f"{r.citation_precision * 100:.0f}% ({r.verified_citations}/{r.total_citations})",
                str(r.loop_interventions),
                f"{r.tokens:,}",
                f"{r.latency_sec:.1f}s",
            )
        console.print(table)

        abstain_str = (
            f"{summary.abstention_accuracy * 100:.0f}%"
            if summary.abstention_accuracy is not None
            else "N/A"
        )
        console.print(
            Panel(
                f"[bold]Passed:[/bold] {summary.passed_tasks}/{summary.total_tasks}  |  "
                f"[bold]Citation Precision:[/bold] {summary.citation_precision * 100:.1f}%  |  "
                f"[bold]Abstention Accuracy:[/bold] {abstain_str}\n"
                f"[bold]Verified/Blocked Writes:[/bold] {summary.verified_writes}/{summary.blocked_writes}  |  "
                f"[bold]Loop Guards:[/bold] {summary.loop_interventions}  |  "
                f"[bold]Total Tokens:[/bold] {summary.total_tokens:,} ({summary.total_latency_sec:.1f}s)",
                title="[bold cyan]Eval Summary[/bold cyan]",
                border_style="cyan",
            )
        )

        if output.strip():
            out_path = Path(output.strip()).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
            console.print(f"\n[green]Saved JSON report to {out_path}[/green]")
