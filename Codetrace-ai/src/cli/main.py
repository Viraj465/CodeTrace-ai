"""
Codetrace-ai: Autonomous entry point to code engine.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Getting Rich's Unicode to render in PowerShell / Windows Terminal takes three
# separate nudges — console code page, Python streams, and Rich itself.
if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    os.environ.setdefault("RICH_LEGACY_WINDOWS", "0")

import typer
from rich.console import Console

from ..config import configure_quiet_runtime, load_user_dotenv

configure_quiet_runtime()
load_user_dotenv()

from .commands import register_commands
from .commands.chat_cmd import _validate_offline_config as _validate_offline_config_impl
from .commands.visualize_cmd import _build_viz_data
from .config_helpers import (
    ensure_config as _ensure_config,
    run_setup_wizard as _run_setup_wizard_impl,
)
from .mcp_registry import resolve_mcp_server_path as _resolve_mcp_server_path
from .project_helpers import get_project_root as _get_project_root
from .ui_helpers import (
    GradientBarColumn,
    print_banner as _print_banner,
    print_system_info_panel,
)

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="codetrace",
    help="CodeTrace-ai: Autonomous System Architect",
    add_completion=False,
)

console = Console(legacy_windows=False)

__all__ = [
    "GradientBarColumn",
    "_build_viz_data",
    "_resolve_mcp_server_path",
    "_run_setup_wizard",
    "_validate_offline_config",
    "app",
    "console",
    "ensure_config",
    "get_project_root",
    "print_banner",
    "print_system_info",
]


def print_banner() -> None:
    """Print the CodeTrace banner on the shared CLI console."""
    _print_banner(console)


def print_system_info() -> None:
    """Print the compact host system environment panel."""
    print_system_info_panel(console)


def get_project_root(path: str) -> Path:
    """Resolve and validate ``path`` on the shared CLI console."""
    return _get_project_root(path, console)


def ensure_config() -> None:
    """Ensure global ~/.codetrace/config.json exists, prompting if missing."""
    _ensure_config(console)


def _run_setup_wizard(config_path: Path, is_reconfigure: bool = False) -> None:
    """Launch the interactive setup wizard on the shared CLI console."""
    _run_setup_wizard_impl(config_path, console, is_reconfigure=is_reconfigure)


def _validate_offline_config(config_path: Path) -> None:
    """Validate that ``config_path`` configures local Ollama in --offline mode."""
    _validate_offline_config_impl(config_path, console=console)


register_commands(app)

if __name__ == "__main__":
    app()
