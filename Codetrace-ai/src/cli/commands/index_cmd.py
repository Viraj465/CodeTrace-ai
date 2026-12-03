"""Codebase indexing command (local folders and remote GitHub/GitLab URLs)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn

from ...config import get_project_db_dir
from ...constants import CHROMA_SUBDIR, GRAPH_DB_FILENAME
from ..project_helpers import (
    _redact_url_creds,
    clone_repo as _clone_repo,
    parse_github_url as _parse_github_url,
    repo_cache_dir as _repo_cache_dir,
)


def _print_remote_chat_hint(console, repo_dir: Path) -> None:
    """Tell the user where an indexed remote repo lives and how to query it."""
    console.print(
        f"\n[dim]Repository and index kept at:[/dim] [bold]{repo_dir}[/bold]\n"
        f"[dim]To ask about it:[/dim] [cyan]cd \"{repo_dir}\" && codetrace chat[/cyan]"
    )


def register(app: typer.Typer) -> None:
    """Register the ``index`` command onto ``app``."""

    @app.command()
    def index(path: str = typer.Argument(".", help="Target directory or GitHub URL to index")):
        """
        Scan the codebase, extract AST, and index into the Graph & Vector databases.

        Supports both local directories and remote GitHub/GitLab URLs:
          codetrace index .
          codetrace index https://github.com/user/repo
          codetrace index https://github.com/user/repo/tree/develop
        """
        from .. import main as main_mod

        console = main_mod.console
        main_mod.print_banner()
        main_mod.print_system_info()

        cloned_dir = None
        repo_info = _parse_github_url(path)

        if repo_info:
            repo_dir = _repo_cache_dir(repo_info["clone_url"], repo_info["branch"])
            updating = (repo_dir / ".git").exists()
            action = "Updating" if updating else "Cloning"
            console.print(f"\n[bold blue]{action} remote repository...[/bold blue]")
            if repo_info["clone_url"].startswith("http://"):
                console.print(
                    "[yellow]Warning: Cloning over cleartext http://; prefer https:// or git@.[/yellow]"
                )
            console.print(f"  URL:    [dim]{_redact_url_creds(repo_info['clone_url'])}[/dim]")
            if repo_info["branch"]:
                console.print(f"  Branch: [dim]{repo_info['branch']}[/dim]")
            console.print()

            try:
                status = "Fetching latest commit..." if updating else "Running git clone --depth 1..."
                with console.status(f"[bold cyan]{status}", spinner="dots"):
                    cloned_dir = _clone_repo(repo_info["clone_url"], repo_info["branch"], dest=repo_dir)
                verb = "Updated" if updating else "Cloned to"
                console.print(f"  [green]\u2713 {verb}:[/green] [dim]{cloned_dir}[/dim]\n")
            except RuntimeError as e:
                console.print(f"[bold red]Clone failed:[/bold red] {_redact_url_creds(str(e))}")
                raise typer.Exit(1)

            target_dir = cloned_dir
        else:
            target_dir = main_mod.get_project_root(path)

        from ...backend.vector_store import VectorStore, VectorStoreConfig
        from ...core.database.sync_manager import SyncManager
        from ...core.graph.orchestrator import GraphOrchestrator
        from ...core.index_sync import index_project_directory

        db_dir = get_project_db_dir(target_dir)
        if not db_dir.exists():
            db_dir.mkdir(parents=True, exist_ok=True)
            SyncManager(db_dir=str(db_dir))

        console.print("[bold blue]Starting Codetrace Indexer[/bold blue] \U0001f680")
        console.print(f"Target: [dim]{target_dir}[/dim]\n")

        with console.status("[bold cyan]Waking up Vector Models and DB connections...", spinner="point"):
            sync_manager = SyncManager(db_dir=str(db_dir))
            fast_mode = bool(sync_manager.get_metadata("fast_mode", False))
            orchestrator = GraphOrchestrator()

            vs_config = VectorStoreConfig(
                persist_dir=str(db_dir / CHROMA_SUBDIR),
                use_reranker=not fast_mode,
            )
            vector_store = VectorStore(config=vs_config)

            orchestrator.graph.db_path = db_dir / GRAPH_DB_FILENAME
            orchestrator.graph._init_db()
            orchestrator.graph.load_from_db()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=False,
        ) as progress:
            task = progress.add_task("[cyan]Scanning & Indexing files...", total=1)
            stats = index_project_directory(
                target_dir,
                sync_manager,
                orchestrator,
                vector_store,
                progress_advance=lambda n: progress.advance(task, n),
                set_total=lambda total: progress.update(task, total=max(1, total)),
            )

        if stats["supported_count"] == 0:
            console.print("[yellow]No supported code files found in this directory.[/yellow]")

        if stats["up_to_date"]:
            console.print("[bold green]\u2713 Codebase is fully up to date![/bold green]")
        elif stats["changed_supported_count"] > 0:
            if stats["failed_files"]:
                console.print(
                    f"[yellow]⚠ {len(stats['failed_files'])} file(s) could not be parsed and will be "
                    f"retried on the next index run (see the log for details).[/yellow]"
                )
            console.print(f"\n[bold green]\u2713 Indexing complete in {stats['elapsed']:.2f}s![/bold green]")
        elif stats["changed_all_count"] > 0:
            console.print("\n[bold green]\u2713 Snapshot update complete (no supported code deltas).[/bold green]")

        if cloned_dir:
            _print_remote_chat_hint(console, cloned_dir)
