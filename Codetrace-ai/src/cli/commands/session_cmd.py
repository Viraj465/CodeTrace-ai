"""Session history, Markdown export, and MCP server stdio CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown

from ...config import get_project_db_dir
from ...constants import CHATS_DB_FILENAME
from ..project_helpers import get_project_root as _get_project_root
from ..ui_helpers import print_banner as _print_banner


def register(app: typer.Typer) -> None:
    """Register ``history``, ``export``, and ``mcp`` commands onto ``app``."""

    @app.command()
    def history(
        search: str = typer.Option("", "--search", "-s", help="Search messages across all chat sessions"),
    ):
        """List recent chat sessions for this project, or search message history."""
        from .. import main as main_mod

        console = main_mod.console
        target_dir = main_mod.get_project_root(".")
        db_dir = get_project_db_dir(target_dir)
        db_path = db_dir / CHATS_DB_FILENAME

        if not db_path.exists():
            console.print("[yellow]No chat history found. Run 'codetrace chat' first.[/yellow]")
            raise typer.Exit(0)

        from ...backend.chat_store import ChatStore

        store = ChatStore(db_path)
        try:
            if search.strip():
                hits = store.search(search.strip())
                if not hits:
                    console.print(f"[yellow]No messages found matching '{search}'.[/yellow]")
                    raise typer.Exit(0)
                from rich.table import Table

                table = Table(title=f"Chat Search: {search}", border_style="cyan")
                table.add_column("Session", style="bold cyan", width=10)
                table.add_column("Role", width=10)
                table.add_column("Snippet", style="white")
                table.add_column("Timestamp", style="dim")
                for h in hits:
                    table.add_row(h["session_id"], h["role"], h["content"], h["timestamp"] or "")
                console.print(table)
                return

            sessions = store.list_sessions()
        finally:
            store.close()

        if not sessions:
            console.print("[yellow]No chat sessions found.[/yellow]")
            raise typer.Exit(0)

        from rich.table import Table

        table = Table(title="Chat History", border_style="cyan")
        table.add_column("ID", style="bold cyan", width=10)
        table.add_column("First Question", style="white")
        table.add_column("Messages", justify="center", style="green")
        table.add_column("Last Active", style="dim")

        for s in sessions:
            table.add_row(s["id"], s["title"], str(s["message_count"]), s["updated_at"] or "")

        console.print(table)
        console.print("\n[dim]Resume a session:[/dim] [cyan]codetrace chat --resume <ID>[/cyan]")

    @app.command()
    def export(
        session_id: str = typer.Argument(..., help="Session ID to export"),
        output: str = typer.Option("", "--output", "-o", help="Output file path (default: stdout)"),
    ):
        """Export a chat session as a Markdown document."""
        from .. import main as main_mod

        console = main_mod.console
        target_dir = main_mod.get_project_root(".")
        db_dir = get_project_db_dir(target_dir)
        db_path = db_dir / CHATS_DB_FILENAME

        if not db_path.exists():
            console.print("[red]No chat history found.[/red]")
            raise typer.Exit(1)

        from ...backend.chat_store import ChatStore

        store = ChatStore(db_path)
        try:
            if not store.session_exists(session_id):
                console.print(f"[red]Session '{session_id}' not found.[/red]")
                raise typer.Exit(1)
            md = store.export_session(session_id)
        finally:
            store.close()

        if output:
            Path(output).write_text(md, encoding="utf-8")
            console.print(f"[green]Exported to {output}[/green]")
        else:
            console.print(Markdown(md))

    @app.command()
    def mcp(
        project: str = typer.Argument(".", help="Path to the indexed project"),
        port: Optional[int] = typer.Option(None, "--port", "-p", hidden=True),
        host: Optional[str] = typer.Option(None, "--host", "-h", hidden=True),
    ):
        """
        Start the Codetrace MCP server (stdio) for IDE integration.

        stdout carries JSON-RPC only; every human-facing line writes to stderr.
        """
        err = Console(stderr=True, legacy_windows=False)
        _print_banner(err)

        if port is not None or host is not None:
            err.print(
                "[yellow]Note: --port/--host are ignored. The MCP server uses stdio "
                "and is launched by your IDE, not reached over HTTP.[/yellow]"
            )

        project_path = _get_project_root(project, err)
        db_dir = get_project_db_dir(project_path)

        if not db_dir.exists():
            err.print(f"[bold red]Error: No .codetrace directory found at {db_dir}[/bold red]")
            err.print("Run 'codetrace index .' on the project first.")
            raise typer.Exit(1)

        err.print(f"[bold cyan]Starting MCP server (stdio) for project: {project_path}[/bold cyan]")
        err.print()

        try:
            import asyncio
            from codetrace_mcp.server import main as mcp_main

            asyncio.run(mcp_main(str(project_path)))
        except ImportError as e:
            err.print("[bold red]Error: MCP server not available[/bold red]")
            err.print(f"Make sure codetrace_mcp is installed: {e}")
            raise typer.Exit(1)
        except Exception as e:
            err.print(f"[bold red]MCP server error: {e}[/bold red]")
            raise typer.Exit(1)
