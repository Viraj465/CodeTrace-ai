"""CLI command registration package."""

from __future__ import annotations

import typer

from . import chat_cmd, eval_cmd, index_cmd, session_cmd, settings_cmd, setup_cmd, visualize_cmd


def register_commands(app: typer.Typer) -> None:
    """Attach all CodeTrace subcommands onto the Typer ``app`` instance."""
    chat_cmd.register(app)
    setup_cmd.register(app)
    index_cmd.register(app)
    settings_cmd.register(app)
    visualize_cmd.register(app)
    session_cmd.register(app)
    eval_cmd.register(app)
