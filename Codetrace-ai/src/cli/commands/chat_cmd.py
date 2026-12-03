"""Interactive `codetrace chat` command and offline validation helper."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import typer
from rich.console import Group
from rich.live import Live
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.text import Text

from ...config import get_project_db_dir, get_user_config_path, load_user_config
from ...constants import (
    CHATS_DB_FILENAME,
    CHROMA_SUBDIR,
    GRAPH_DB_FILENAME,
    LOOPBACK_HOSTS,
)
from ..config_helpers import enable_offline_mode, looks_like_api_key
from ..project_helpers import _redact_url_creds


def _live_preview_markdown(text: str, max_lines: int, width: int = 100) -> Markdown:
    """Return a viewport-bounded Markdown tail (accounting for line wrapping) for transient Live."""
    limit = max(6, max_lines)
    col_width = max(24, width - 4)
    lines = (text or "").splitlines()
    if len(lines) <= limit and sum(max(1, (len(ln) // col_width) + 1) for ln in lines) <= limit:
        return Markdown(text)

    kept: list[str] = []
    used_rows = 0
    for ln in reversed(lines):
        row_cost = max(1, (len(ln) // col_width) + 1)
        if kept and used_rows + row_cost > limit:
            break
        kept.append(ln)
        used_rows += row_cost
    kept.reverse()

    cut_idx = len(lines) - len(kept)
    prefix_fences = sum(1 for ln in lines[:cut_idx] if ln.lstrip().startswith("```"))
    tail = "\n".join(kept)
    if prefix_fences % 2 == 1:
        tail = "```\n" + tail
    return Markdown(tail)


def _validate_offline_config(config_path: Path, console=None) -> None:
    """Fail closed in --offline mode unless config.json points to local Ollama."""
    if console is None:
        from .. import main as main_mod

        console = main_mod.console

    if not config_path.exists():
        console.print(
            "\n[bold red]Error:[/bold red] --offline mode requires a local Ollama configuration "
            "(localhost / 127.0.0.1 / ::1), but no config.json was found.\n"
        )
        raise typer.Exit(1)
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        console.print(f"\n[bold red]Error:[/bold red] --offline mode could not read config.json: {e}\n")
        raise typer.Exit(1)
    if not isinstance(cfg, dict):
        console.print("\n[bold red]Error:[/bold red] --offline mode requires a valid JSON object in config.json.\n")
        raise typer.Exit(1)

    provider = (cfg.get("provider") or "").strip().lower()
    base_url = (cfg.get("base_url") or "").strip()
    host = (urlsplit(base_url).hostname or "").lower() if base_url else ""
    is_local_ollama = provider == "ollama" and (not base_url or host in LOOPBACK_HOSTS)
    if not is_local_ollama:
        console.print(
            f"\n[bold red]Error:[/bold red] --offline mode refuses non-local LLM endpoints "
            f"(provider='{provider or 'unknown'}', base_url='{_redact_url_creds(base_url) or 'default'}').\n"
            f"Configure local Ollama (localhost / 127.0.0.1 / ::1) or run without --offline.\n"
        )
        raise typer.Exit(1)


def register(app: typer.Typer) -> None:
    """Register the ``chat`` command onto ``app``."""

    @app.command()
    def chat(
        resume: str = typer.Option("", "--resume", "-r", help="Resume a previous session by ID"),
        offline: bool = typer.Option(
            False,
            "--offline",
            help="Run in strict air-gapped mode (requires cached models)",
        ),
    ):
        """
        Launch the interactive AI Architect chat loop.
        Use --resume <session_id> to continue a previous session.
        """
        from .. import main as main_mod

        console = main_mod.console
        if offline:
            enable_offline_mode()

        main_mod.print_banner()
        main_mod.print_system_info()
        target_dir = main_mod.get_project_root(".")
        db_dir = get_project_db_dir(target_dir)

        if not db_dir.exists():
            console.print("[red]Error: Repository not indexed. Run 'codetrace index .' first.[/red]")
            raise typer.Exit(1)

        from ...core.database.sync_manager import SyncManager

        fast_mode = False
        try:
            sync_manager_meta = SyncManager(db_dir=str(db_dir))
            manifest_hash = sync_manager_meta.get_metadata("manifest_hash")
            fast_mode = bool(sync_manager_meta.get_metadata("fast_mode", False))
            if not manifest_hash:
                console.print(
                    "[yellow]Index metadata is missing. Run 'codetrace index .' to refresh DB coverage.[/yellow]"
                )
        except Exception:
            pass

        config_path = get_user_config_path()
        if offline and config_path.exists():
            _validate_offline_config(config_path, console=console)

        main_mod.ensure_config()

        if offline:
            _validate_offline_config(config_path, console=console)

        with console.status("[bold cyan]Waking up the Architect (loading Graph & Vectors)...", spinner="point"):
            from ...backend.chat_store import ChatStore
            from ...backend.vector_store import VectorStore, VectorStoreConfig
            from ...core.agents.retriever import AgentOrchestrator
            from ...core.agents.tools import clear_pending_writes
            from ...core.graph.builder import CodeGraph
            from ...core.ollama_locator import UNABLE_TO_LOCATE_MANIFEST_MSG, boot_local_ollama_with_manifests
            from ..diff_viewer import apply_pending_write_batches as _apply_pending_write_batches

            try:
                raw_cfg = load_user_config(config_path)
                if str(raw_cfg.get("provider", "")).lower() == "ollama":
                    booted, root = boot_local_ollama_with_manifests(
                        raw_cfg.get("base_url") or "http://localhost:11434"
                    )
                    if not booted and root is None:
                        console.print(f"[yellow]{UNABLE_TO_LOCATE_MANIFEST_MSG}[/yellow]")
            except Exception:
                pass

            vs_config = VectorStoreConfig(
                persist_dir=str(db_dir / CHROMA_SUBDIR),
                use_reranker=not fast_mode,
            )
            vector_store = VectorStore(config=vs_config)

            graph = CodeGraph()
            graph.db_path = db_dir / GRAPH_DB_FILENAME
            graph._init_db()
            graph.load_from_db()

            try:
                agent = AgentOrchestrator(vector_store, graph)
            except ValueError as e:
                console.print(f"[red]Configuration Error: {e}[/red]")
                raise typer.Exit(1)

        console.print("[bold green]Architect is online! Type 'exit' or 'quit' to stop.[/bold green]")
        if getattr(agent, "_is_ollama", False):
            console.print(
                f"[dim]Ollama context window: {agent._ollama_num_ctx:,} tokens "
                f"({getattr(agent, '_ollama_ctx_source', 'auto')}). "
                f"Change with 'codetrace set-ctx'.[/dim]"
            )

        chat_store = ChatStore(db_dir / CHATS_DB_FILENAME)
        try:
            resolved_resume = resume.strip()
            if resolved_resume.lower() == "latest":
                resolved_resume = chat_store.get_latest_session_id() or ""

            if resolved_resume and chat_store.session_exists(resolved_resume):
                session_id = resolved_resume
                prev = chat_store.get_messages(session_id, limit=4)
                console.print(
                    f"[dim]Resuming session [bold]{session_id}[/bold] ({len(prev)} messages loaded)[/dim]"
                )
            else:
                session_id = chat_store.create_session(project=str(target_dir))
                if resume:
                    console.print(f"[yellow]Session '{resume}' not found — starting a new session.[/yellow]")
                console.print(f"[dim]Session: {session_id}[/dim]")

            console.print("-" * 60)

            from ..loading_hints import LoadingIndicator

            try:
                show_tips = bool(load_user_config(get_user_config_path()).get("show_tips", True))
            except Exception:
                show_tips = True

            try:
                files = SyncManager(db_dir=str(db_dir)).list_indexed_files(limit=1000)
                project_exts = {Path(f).suffix.lower() or Path(f).name.lower() for f in files}
            except Exception:
                project_exts = set()

            while True:
                query = Prompt.ask("\n[bold cyan]You[/bold cyan]")

                if query.strip().lower() in ["exit", "quit"]:
                    chat_store.close()
                    console.print("[bold magenta]Shutting down Architect. Goodbye![/bold magenta]")
                    break

                if query.strip().lower() == "/clear":
                    session_id = chat_store.create_session(project=str(target_dir))
                    console.print(f"[dim]New session started: {session_id}[/dim]")
                    continue

                if not query.strip():
                    continue

                if looks_like_api_key(query):
                    console.print(
                        "[bold yellow]⚠  That looks like an API key, not a question![/bold yellow]\n"
                        "[dim]Your key was NOT sent to the model.\n"
                        "To update your configuration, run:[/dim] [cyan]codetrace config[/cyan]"
                    )
                    continue

                indicator = None
                _reasoning_status = None
                live = None
                try:
                    full_response = ""
                    memory_stopped = False
                    indicator = LoadingIndicator(
                        console,
                        query=query,
                        project_exts=project_exts,
                        show_tips=show_tips,
                    )

                    while True:
                        streaming_started = False
                        final_printed = False
                        full_response = ""
                        live = None
                        _reasoning_status = None
                        _reasoning_buf = ""
                        memory_event = None

                        indicator.start()
                        for event in agent.stream(
                            query, chat_history=chat_store.get_history_for_llm(session_id)
                        ):
                            evt_type = event["type"]

                            if evt_type == "thought":
                                if live:
                                    live.stop()
                                    live = None
                                    streaming_started = False
                                    full_response = ""
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                    _reasoning_buf = ""
                                indicator.start(
                                    tool=event.get("tool"),
                                    detail=event.get("message", ""),
                                )

                            elif evt_type == "tool_end":
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                    _reasoning_buf = ""
                                indicator.start(tool=None, detail="")

                            elif evt_type == "reasoning":
                                chunk = event.get("content", "")
                                if not isinstance(chunk, str) or not chunk:
                                    continue
                                _reasoning_buf += chunk
                                indicator.stop()
                                if _reasoning_status is None:
                                    _reasoning_status = console.status("", spinner="dots")
                                    _reasoning_status.start()
                                tail = " ".join(_reasoning_buf.split())[-90:]
                                _reasoning_status.update(f"[dim italic]thinking… {tail}[/dim italic]")

                            elif evt_type == "token":
                                token_text = event.get("content", "")
                                if not isinstance(token_text, str):
                                    token_text = str(token_text)
                                if not token_text:
                                    continue
                                indicator.stop()
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                    _reasoning_buf = ""
                                if not streaming_started:
                                    streaming_started = True
                                    live = Live(
                                        console=console,
                                        refresh_per_second=10,
                                        transient=True,
                                        vertical_overflow="crop",
                                    )
                                    live.start()
                                full_response += token_text
                                max_vis = max(6, (console.size.height or 24) - 8)
                                live.update(
                                    Group(
                                        Text.from_markup("\n[bold dark_orange]Architect:[/bold dark_orange]"),
                                        _live_preview_markdown(
                                            full_response,
                                            max_vis,
                                            width=console.size.width or 100,
                                        ),
                                    )
                                )

                            elif evt_type == "notice":
                                indicator.stop()
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                if live:
                                    live.stop()
                                    live = None
                                    streaming_started = False
                                console.print(f"[dim]ℹ {event.get('message', '')}[/dim]")

                            elif evt_type == "memory_limit":
                                indicator.stop()
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                if live:
                                    live.stop()
                                    live = None
                                memory_event = event
                                console.print(f"\n[bold yellow]⚠ {event.get('message', '')}[/bold yellow]")
                                break

                            elif evt_type == "done":
                                indicator.stop()
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                if live:
                                    live.stop()
                                    live = None
                                if full_response and not final_printed:
                                    console.print("\n[bold dark_orange]Architect:[/bold dark_orange]")
                                    console.print(Markdown(full_response))
                                    final_printed = True

                            elif evt_type == "error":
                                indicator.stop()
                                if _reasoning_status:
                                    _reasoning_status.stop()
                                    _reasoning_status = None
                                if live:
                                    live.stop()
                                    live = None
                                err_msg = " ".join(
                                    str(event.get("message") or "").split()
                                ) or "Unknown error (no detail reported)"
                                console.print(f"\n[bold red]Architect Error:[/bold red] {err_msg}")
                                break

                            elif evt_type == "usage":
                                indicator.stop()
                                turn_usage = event.get("turn")
                                if turn_usage:
                                    console.print(turn_usage.format())

                            elif evt_type == "normalized":
                                indicator.stop()
                                full_response = event.get("content", "")
                                if live:
                                    live.stop()
                                    live = None
                                if full_response:
                                    console.print("\n[bold dark_orange]Architect:[/bold dark_orange]")
                                    console.print(Markdown(full_response))
                                    final_printed = True

                        indicator.stop()
                        if memory_event is None:
                            break

                        choice = Prompt.ask(
                            "[yellow]Continue this question with the smaller context window?[/yellow]",
                            choices=["y", "n"],
                            default="y",
                        )
                        if choice.lower() == "y":
                            clear_pending_writes()
                            console.print("[dim]Retrying with the reduced window…[/dim]")
                            continue

                        memory_stopped = True
                        clear_pending_writes()
                        console.print(
                            "[dim]Stopped. The context window stays reduced for the rest "
                            "of the session (raise it with 'codetrace set-ctx').[/dim]"
                        )
                        break

                    _apply_pending_write_batches(console, target_dir, graph, vector_store)
                    console.print("-" * 60)

                    if not memory_stopped:
                        chat_store.add_message(session_id, "user", query)
                        if full_response:
                            chat_store.add_message(session_id, "assistant", full_response)

                except Exception as e:
                    clear_pending_writes()
                    for active_ui in (indicator, _reasoning_status, live):
                        if active_ui is not None:
                            try:
                                active_ui.stop()
                            except Exception:
                                pass
                    error_text = str(e)
                    if "Recursion limit" in error_text:
                        console.print(
                            "[bold red]API Error:[/bold red] Workflow recursion limit reached before stop condition.\n"
                            "[yellow]Try asking for one edit batch at a time (the agent now processes edits in batches).[/yellow]"
                        )
                    else:
                        console.print(f"[bold red]API Error: {e}[/bold red]")
        finally:
            chat_store.close()
