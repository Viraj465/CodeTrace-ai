"""Project initialization and IDE MCP registration CLI commands."""

from __future__ import annotations

import sys

import typer
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from ...config import get_project_db_dir, get_user_codetrace_dir, get_user_config_path
from ...constants import (
    CHROMA_SUBDIR,
    DEFAULT_QUERY_CONDITION_MODEL,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RETRIEVAL_ALIGN_MODEL,
    GRAPH_DB_FILENAME,
)
from ..config_helpers import (
    enable_offline_mode,
    register_mcp as _register_mcp,
    setup_provider_from_flag as _setup_provider_from_flag,
    sync_mcp_configs as _sync_mcp_configs,
)
from ..mcp_registry import resolve_mcp_server_path
from ..ui_helpers import GradientBarColumn
from .chat_cmd import _validate_offline_config


def register(app: typer.Typer) -> None:
    """Register ``init`` and ``register-mcp`` commands onto ``app``."""

    @app.command()
    def init(
        path: str = typer.Argument(".", help="Target directory to initialize and index"),
        fast: bool = typer.Option(False, "--fast", help="Skip cross-encoder reranker (faster search & less RAM)"),
        llm: str = typer.Option(
            "", "--llm", help="Pre-select LLM provider (groq/openai/anthropic/gemini/ollama/openrouter/custom)"
        ),
        model: str = typer.Option("", "--model", help="Pre-select model name when using --llm"),
        offline: bool = typer.Option(
            False, "--offline", help="Run in strict air-gapped mode (requires cached models)"
        ),
    ):
        """
        One-command setup: config -> download models -> index codebase -> register MCP.

        After this, just run 'codetrace chat' to start.
        """
        from .. import main as main_mod

        console = main_mod.console
        if offline:
            enable_offline_mode()

        main_mod.print_banner()
        target_dir = main_mod.get_project_root(path)
        db_dir = get_project_db_dir(target_dir)

        console.print("[bold]Starting Codetrace Setup[/bold]\n")

        console.print("[bold cyan]Step 1/4[/bold cyan] – Configuration")
        global_dir = get_user_codetrace_dir()
        global_dir.mkdir(parents=True, exist_ok=True)
        config_path = get_user_config_path()

        if offline and config_path.exists():
            _validate_offline_config(config_path, console=console)

        if config_path.exists():
            console.print("  [green]✓ Config already exists – skipping[/green]")
        elif llm:
            _setup_provider_from_flag(llm, model, config_path, console, offline=offline)
        else:
            main_mod._run_setup_wizard(config_path, is_reconfigure=False)

        if offline:
            _validate_offline_config(config_path, console=console)
        console.print()

        console.print("[bold cyan]Step 2/4[/bold cyan] – Downloading Embedding Models")

        def _download_model(model_name: str) -> str:
            from sentence_transformers import SentenceTransformer

            SentenceTransformer(model_name)
            return model_name

        with console.status(
            f"  [cyan]Downloading {DEFAULT_RETRIEVAL_ALIGN_MODEL} + {DEFAULT_QUERY_CONDITION_MODEL}...",
            spinner="dots",
        ):
            for model_name in [DEFAULT_RETRIEVAL_ALIGN_MODEL, DEFAULT_QUERY_CONDITION_MODEL]:
                name = _download_model(model_name)
                console.print(f"  [green]✓ {name}[/green]")

            if fast:
                console.print(
                    "  [dim]--fast enabled: skipping cross-encoder reranker (using RRF hybrid search)[/dim]"
                )
            else:
                try:
                    from flashrank import Ranker

                    Ranker(model_name=DEFAULT_RERANKER_MODEL)
                    console.print(f"  [green]✓ {DEFAULT_RERANKER_MODEL}[/green]")
                except Exception as exc:
                    console.print(
                        f"  [yellow]⚠ Could not pre-cache reranker ({exc}); "
                        f"search will fall back to RRF if offline.[/yellow]"
                    )
        console.print()

        console.print("[bold cyan]Step 3/4[/bold cyan] – Indexing Codebase")
        from ...backend.vector_store import VectorStore, VectorStoreConfig
        from ...core.database.sync_manager import SyncManager
        from ...core.graph.orchestrator import GraphOrchestrator
        from ...core.index_sync import index_project_directory

        if not db_dir.exists():
            db_dir.mkdir(parents=True, exist_ok=True)
            SyncManager(db_dir=str(db_dir))

        with console.status("  [cyan]Booting vector models and DB connections...", spinner="point"):
            sync_manager = SyncManager(db_dir=str(db_dir))
            sync_manager.set_metadata("fast_mode", bool(fast))
            orchestrator = GraphOrchestrator()

            vs_config = VectorStoreConfig(
                persist_dir=str(db_dir / CHROMA_SUBDIR),
                use_reranker=not fast,
            )
            vector_store = VectorStore(config=vs_config)

            orchestrator.graph.db_path = db_dir / GRAPH_DB_FILENAME
            orchestrator.graph._init_db()
            orchestrator.graph.load_from_db()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            GradientBarColumn(),
            transient=False,
        ) as progress:
            task = progress.add_task("  [cyan]Scanning & Indexing files...", total=1)
            stats = index_project_directory(
                target_dir,
                sync_manager,
                orchestrator,
                vector_store,
                progress_advance=lambda n: progress.advance(task, n),
                set_total=lambda total: progress.update(task, total=max(1, total)),
            )

        if stats["supported_count"] == 0:
            console.print("  [yellow]No supported code files found.[/yellow]")

        if stats["up_to_date"]:
            console.print("  [green]✓ Codebase is already up to date[/green]")
        elif stats["changed_supported_count"] > 0:
            if stats["failed_files"]:
                console.print(
                    f"[yellow]⚠ {len(stats['failed_files'])} file(s) could not be parsed and will be "
                    f"retried on the next index run (see the log for details).[/yellow]"
                )
            console.print(
                f"  [green]✓ Indexed {stats['supported_count']} files in {stats['elapsed']:.2f}s[/green]"
            )
        elif stats["changed_all_count"] > 0:
            console.print("  [green]✓ File snapshots updated (no supported code deltas)[/green]")
        console.print()

        console.print("[bold cyan]Step 4/4[/bold cyan] – Registering MCP for IDEs")
        server_path = resolve_mcp_server_path(target_dir)
        servers_config = {
            "codetrace": {
                "command": sys.executable,
                "args": [str(server_path), "--project", str(target_dir)],
            }
        }
        mcp_results = _register_mcp(servers_config, workspace_dir=target_dir)
        for msg in mcp_results:
            console.print(f"  {msg}")
        console.print()

        console.print(
            Panel(
                f"[bold green]✅ Codetrace is ready![/bold green]\n\n"
                f"  Indexed:  [bold]{target_dir}[/bold]\n"
                f"  MCP:      registered for Claude Code, Cursor + VS Code (project config)\n\n"
                f"  [dim]Try:[/dim] [cyan]codetrace chat[/cyan]",
                title="Setup Complete",
                border_style="green",
            )
        )

    @app.command(
        name="register-mcp",
        help="Register MCP server with IDEs (Cursor, Claude Code, VS Code).",
    )
    def register_mcp(
        path: str = typer.Argument(".", help="Path to the indexed project"),
        sync_existing: bool = typer.Option(
            False, "--sync", help="Also discover and sync existing IDE MCP servers"
        ),
    ):
        """Register the Codetrace MCP server with all supported IDEs."""
        from .. import main as main_mod

        console = main_mod.console
        target_dir = main_mod.get_project_root(path)
        server_path = resolve_mcp_server_path(target_dir)

        servers_config = {
            "codetrace": {
                "command": sys.executable,
                "args": [str(server_path), "--project", str(target_dir)],
            }
        }
        mcp_results = _register_mcp(servers_config, workspace_dir=target_dir)
        for msg in mcp_results:
            console.print(f"  {msg}")
        if sync_existing:
            console.print()
            _sync_mcp_configs(console, workspace_dir=target_dir)
        console.print()
