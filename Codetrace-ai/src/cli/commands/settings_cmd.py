"""LLM provider and context-limit configuration CLI commands."""

from __future__ import annotations

import json

import typer
from rich.panel import Panel
from rich.prompt import Prompt

from ...config import get_user_codetrace_dir, get_user_config_path, save_user_config
from ...constants import DEFAULT_OLLAMA_MIN_CTX
from ..config_helpers import mask_key


def register(app: typer.Typer) -> None:
    """Register ``config``, ``set-ctx``, ``set-default-ctx``, and ``set-model-limits``."""

    @app.command()
    def config():
        """View or update your LLM provider configuration."""
        from .. import main as main_mod

        console = main_mod.console
        main_mod.print_banner()

        global_dir = get_user_codetrace_dir()
        config_path = get_user_config_path()

        if not config_path.exists():
            console.print("[yellow]No configuration found. Starting setup...[/yellow]\n")
            global_dir.mkdir(parents=True, exist_ok=True)
            main_mod._run_setup_wizard(config_path, is_reconfigure=False)
            return

        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

        summary = (
            f"[bold]Provider:[/bold]  {cfg.get('provider', 'N/A')}\n"
            f"[bold]API Key:[/bold]   {mask_key(cfg.get('api_key', ''))}\n"
            f"[bold]Model:[/bold]     {cfg.get('model_name') or '(default)'}"
        )
        if cfg.get("base_url"):
            summary += f"\n[bold]Endpoint:[/bold]  {cfg['base_url']}"
        if cfg.get("provider", "").lower() == "custom":
            summary += f"\n[bold]API Style:[/bold] {cfg.get('api_style', 'openai')}"
        if cfg.get("provider", "").lower() == "ollama":
            summary += (
                f"\n[bold]Ollama num_ctx:[/bold] "
                f"{cfg.get('ollama_num_ctx', 'hardware auto-detect')}"
                f"\n[bold]CTX Backoff:[/bold]    "
                f"{cfg.get('ollama_ctx_backoff', 0.5)}"
            )
        else:
            summary += (
                f"\n[bold]Context:[/bold]   "
                f"{cfg.get('context_window', 'auto-detect / fallback')}"
                f"\n[bold]Max output:[/bold] "
                f"{cfg.get('max_output_tokens', 'auto-detect')}"
            )

        console.print(Panel(summary, title="Current Configuration", border_style="cyan"))

        overwrite = Prompt.ask(
            "\n[yellow]Overwrite this configuration?[/yellow]",
            choices=["y", "n"],
            default="n",
        )
        if overwrite.lower() == "y":
            main_mod._run_setup_wizard(config_path, is_reconfigure=True)
        else:
            console.print("[dim]Configuration unchanged.[/dim]")

    @app.command(name="set-ctx")
    def set_ctx(
        tokens: int = typer.Argument(
            -1,
            help=(
                "Ollama context window (num_ctx) in tokens, e.g. 16384. "
                "Use 0 to clear the override and return to hardware auto-detection. "
                "Omit to leave the window unchanged (e.g. when only setting --backoff)."
            ),
        ),
        backoff: float = typer.Option(
            None,
            "--backoff",
            help=(
                "Fraction of the window KEPT each time it auto-lowers under memory "
                "pressure (0.5 = halve, 0.75 = gentler). Range 0.25–0.9."
            ),
        ),
    ):
        """Configure the Ollama context window (num_ctx) and its auto-lowering step."""
        from .. import main as main_mod

        console = main_mod.console
        main_mod.print_banner()

        config_path = get_user_config_path()
        if not config_path.exists():
            console.print("[red]No configuration found. Run 'codetrace config' first.[/red]")
            raise typer.Exit(1)

        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("provider", "").lower() != "ollama":
            console.print(
                f"[red]This command is for Ollama models only (current provider: "
                f"'{cfg.get('provider', 'N/A')}').[/red]\n"
                "[yellow]Use 'codetrace set-model-limits' or 'codetrace set-default-ctx' "
                "for cloud models.[/yellow]"
            )
            raise typer.Exit(1)

        if tokens == -1 and backoff is None:
            cur_ctx = cfg.get("ollama_num_ctx")
            cur_bo = cfg.get("ollama_ctx_backoff", 0.5)
            console.print(
                f"[cyan]Ollama num_ctx:[/cyan] {f'{cur_ctx:,} tokens' if cur_ctx else 'hardware auto-detect'}\n"
                f"[cyan]Auto-lower backoff:[/cyan] {cur_bo}"
            )
            return

        if tokens == 0:
            cfg.pop("ollama_num_ctx", None)
            console.print("[green]Cleared manual num_ctx — reverting to hardware auto-detection.[/green]")
        elif tokens != -1:
            if tokens < DEFAULT_OLLAMA_MIN_CTX:
                console.print(f"[red]num_ctx must be at least {DEFAULT_OLLAMA_MIN_CTX} tokens.[/red]")
                raise typer.Exit(1)
            cfg["ollama_num_ctx"] = tokens
            console.print(f"[green]Ollama num_ctx set to {tokens:,} tokens.[/green]")
            if tokens >= 65536:
                console.print(
                    "[dim]Heads up: large windows need substantial GPU memory. "
                    "If Ollama OOMs or slows down, lower this value.[/dim]"
                )

        if backoff is not None:
            if not (0.25 <= backoff <= 0.9):
                console.print("[red]--backoff must be between 0.25 and 0.9.[/red]")
                raise typer.Exit(1)
            cfg["ollama_ctx_backoff"] = backoff
            console.print(
                f"[green]Auto-lower back-off set to {backoff:g} "
                f"(keeps {backoff:.0%} of the window per step).[/green]"
            )

        save_user_config(cfg, config_path)

    @app.command(name="set-default-ctx")
    def set_default_ctx(
        tokens: int = typer.Argument(
            -1,
            help=(
                "Default context window (in tokens) for cloud models that litellm "
                "doesn't recognise, e.g. 32000. Use 0 to clear and go back to the "
                "8K conservative fallback. Omit to just view the current value."
            ),
        ),
    ):
        """Set the fallback context window for unrecognised cloud models."""
        from .. import main as main_mod

        console = main_mod.console
        main_mod.print_banner()

        config_path = get_user_config_path()
        if not config_path.exists():
            console.print("[red]No configuration found. Run 'codetrace config' first.[/red]")
            raise typer.Exit(1)

        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("provider", "").lower() == "ollama":
            console.print(
                "[red]This command is for cloud models only. "
                "Use 'codetrace set-ctx <N>' to configure Ollama num_ctx.[/red]"
            )
            raise typer.Exit(1)

        current = cfg.get("default_context_window")

        if tokens == -1:
            if current:
                console.print(f"[cyan]Current cloud default context window: {current:,} tokens.[/cyan]")
            else:
                console.print("[cyan]No cloud default set - unmapped cloud models fall back to 32K.[/cyan]")
            return

        if tokens == 0:
            cfg.pop("default_context_window", None)
            console.print("[green]Cleared cloud default - unmapped cloud models now fall back to 32K.[/green]")
        else:
            if tokens < DEFAULT_OLLAMA_MIN_CTX:
                console.print(f"[red]Default context window must be at least {DEFAULT_OLLAMA_MIN_CTX} tokens.[/red]")
                raise typer.Exit(1)
            cfg["default_context_window"] = tokens
            console.print(
                f"[green]Cloud default context window set to {tokens:,} tokens.[/green]\n"
                f"[dim]Applies only to cloud models litellm doesn't recognise; Ollama is unaffected.[/dim]"
            )

        save_user_config(cfg, config_path)

    @app.command(name="set-model-limits")
    def set_model_limits(
        context_window: int | None = typer.Option(
            None, "--context-window", help="Actual maximum context window for the configured cloud model."
        ),
        max_output_tokens: int | None = typer.Option(
            None, "--max-output-tokens", help="Maximum completion tokens for the configured cloud model."
        ),
    ):
        """Set explicit limits for the currently configured cloud model (e.g.: codetrace set-model-limits --context-window 32768 --max-output-tokens 4096)."""
        from .. import main as main_mod

        console = main_mod.console
        main_mod.print_banner()
        config_path = get_user_config_path()
        if not config_path.exists():
            console.print("[red]No configuration found. Run 'codetrace config' first.[/red]")
            raise typer.Exit(1)

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("provider", "").lower() == "ollama":
            console.print(
                "[red]This command is for cloud models only. Use 'codetrace set-ctx' for Ollama.[/red]"
            )
            raise typer.Exit(1)

        if context_window is None and max_output_tokens is None:
            console.print(
                f"Model: {cfg.get('model_name', 'unknown')}\n"
                f"Context window: {cfg.get('context_window', 'auto')}\n"
                f"Max output tokens: {cfg.get('max_output_tokens', 'auto')}"
            )
            return

        if context_window is not None:
            if context_window < DEFAULT_OLLAMA_MIN_CTX:
                console.print(f"[red]--context-window must be at least {DEFAULT_OLLAMA_MIN_CTX}.[/red]")
                raise typer.Exit(1)
            cfg["context_window"] = context_window

        if max_output_tokens is not None:
            if max_output_tokens < 128:
                console.print("[red]--max-output-tokens must be at least 128.[/red]")
                raise typer.Exit(1)
            effective_window = context_window or cfg.get("context_window")
            if isinstance(effective_window, int) and max_output_tokens >= effective_window:
                console.print("[red]--max-output-tokens must be smaller than the context window.[/red]")
                raise typer.Exit(1)
            cfg["max_output_tokens"] = max_output_tokens

        save_user_config(cfg, config_path)
        console.print(
            f"[green]Saved limits for {cfg.get('model_name', 'configured model')}:[/green]\n"
            f"  Context window: {cfg.get('context_window', 'auto')}\n"
            f"  Max output:    {cfg.get('max_output_tokens', 'auto')}"
        )
