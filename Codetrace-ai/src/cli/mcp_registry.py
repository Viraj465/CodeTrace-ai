"""MCP server path resolution and IDE MCP configuration discovery/registration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Callable, Optional

from rich.panel import Panel
from rich.prompt import Prompt


def resolve_mcp_server_path(target_dir: Path) -> Path:
    """
    Locate ``codetrace_mcp/server.py`` inside the installed package, falling
    back to ``target_dir / 'codetrace_mcp' / 'server.py'`` as a last resort.
    """
    try:
        spec = importlib.util.find_spec("codetrace_mcp")
    except (ImportError, ValueError):
        spec = None

    if spec:
        if spec.origin:
            candidate = Path(spec.origin).parent / "server.py"
            if candidate.is_file():
                return candidate
        for location in spec.submodule_search_locations or []:
            candidate = Path(location) / "server.py"
            if candidate.is_file():
                return candidate

    return target_dir / "codetrace_mcp" / "server.py"


def _load_mcp_json(path: Path) -> tuple[dict | None, str | None]:
    """Read an existing JSON MCP config safely without clobbering JSONC files."""
    if not path.exists():
        return {}, None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as e:
        return None, f"not plain JSON ({e.__class__.__name__}) — left untouched"
    if not isinstance(data, dict):
        return None, "unexpected top-level JSON type — left untouched"
    return data, None


def _write_mcp_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def _is_codetrace_entry(config: object) -> bool:
    """Return True if an IDE MCP entry looks like an older global CodeTrace entry."""
    if not isinstance(config, dict):
        return False
    args = [str(a) for a in config.get("args", [])]
    return "--project" in args and any("codetrace_mcp" in a for a in args)


def _remove_legacy_global_entries(server_names: list[str]) -> list[str]:
    """Remove legacy global CodeTrace entries from ~/.cursor and ~/.claude."""
    results = []
    for ide_name, path in (
        ("Cursor (global)", Path.home() / ".cursor" / "mcp.json"),
        ("Claude Code (legacy)", Path.home() / ".claude" / "mcp.json"),
    ):
        data, error = _load_mcp_json(path)
        if error or not data:
            continue
        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            continue
        stale = [n for n in server_names if _is_codetrace_entry(servers.get(n))]
        if not stale:
            continue
        for name in stale:
            del servers[name]
        try:
            _write_mcp_json(path, data)
            results.append(f"[dim]• {ide_name}: removed old global entry from {path}[/dim]")
        except OSError as e:
            results.append(f"[yellow]⚠ {ide_name}: could not clean {path}: {e}[/yellow]")
    return results


def register_mcp(servers: dict[str, dict], workspace_dir: Path | None = None) -> list[str]:
    """Register MCP servers into project-local or global Cursor/Claude/VS Code configs."""
    if workspace_dir is not None:
        targets = [
            ("Claude Code", workspace_dir / ".mcp.json", "mcpServers", False),
            ("Cursor", workspace_dir / ".cursor" / "mcp.json", "mcpServers", False),
            ("VS Code", workspace_dir / ".vscode" / "mcp.json", "servers", True),
        ]
    else:
        targets = [("Cursor (global)", Path.home() / ".cursor" / "mcp.json", "mcpServers", False)]

    results = []
    for ide_name, config_path, key, needs_type in targets:
        existing, error = _load_mcp_json(config_path)
        if error:
            results.append(
                f"[yellow]⚠ {ide_name}: {config_path} is {error}. "
                f"Add the 'codetrace' server there manually.[/yellow]"
            )
            continue
        try:
            section = existing.setdefault(key, {})
            if not isinstance(section, dict):
                results.append(
                    f"[yellow]⚠ {ide_name}: '{key}' in {config_path} is not an object "
                    f"— left untouched.[/yellow]"
                )
                continue
            for server_name, config in servers.items():
                section[server_name] = {"type": "stdio", **config} if needs_type else config
            _write_mcp_json(config_path, existing)
            results.append(f"[green]✓ {ide_name}:[/green] {config_path}")
        except OSError as e:
            results.append(f"[yellow]⚠ {ide_name}: {e}[/yellow]")

    if workspace_dir is not None:
        results.extend(_remove_legacy_global_entries(list(servers)))
    return results


def discover_mcp_servers(workspace_dir: Path | None = None) -> dict[str, dict]:
    """Discover MCP servers defined across global and optional workspace IDE configs."""
    discovered: dict[str, dict] = {}
    targets: list[tuple[Path, str]] = [
        (Path.home() / ".cursor" / "mcp.json", "mcpServers"),
        (Path.home() / ".claude" / "mcp.json", "mcpServers"),
        (Path.home() / ".vscode" / "mcp.json", "servers"),
    ]
    if workspace_dir is not None:
        targets.extend([
            (workspace_dir / ".mcp.json", "mcpServers"),
            (workspace_dir / ".cursor" / "mcp.json", "mcpServers"),
            (workspace_dir / ".vscode" / "mcp.json", "servers"),
        ])

    for path, section_key in targets:
        if not path.exists():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        servers = data.get(section_key, {})
        if not isinstance(servers, dict):
            continue
        for name, cfg in servers.items():
            if not isinstance(cfg, dict):
                continue
            cleaned = (
                {k: v for k, v in cfg.items() if k != "type"}
                if section_key == "servers"
                else dict(cfg)
            )
            discovered[name] = cleaned
    return discovered


def sync_mcp_configs(
    console,
    workspace_dir: Path | None = None,
    prompt_fn: Optional[Callable[..., str]] = None,
) -> None:
    """Interactively discover and sync MCP servers across IDE configurations."""
    ask = prompt_fn or Prompt.ask
    discovered = discover_mcp_servers(workspace_dir=workspace_dir)
    if not discovered:
        console.print("[yellow]No existing MCP servers discovered to sync.[/yellow]")
        return

    console.print(Panel(f"[bold cyan]Found {len(discovered)} MCP servers in your configs[/bold cyan]"))

    server_names = sorted(discovered.keys())
    for i, name in enumerate(server_names, 1):
        console.print(f"  [bold white]{i}.[/bold white] {name}")

    choice = ask(
        "\n[cyan]Enter numbers to sync (comma-separated), 'all' for all, or 'none' to skip[/cyan]",
        default="none",
    ).strip().lower()

    if choice == "none" or not choice:
        return

    selected_servers = {}
    if choice == "all":
        selected_servers = discovered
    else:
        try:
            indices = [int(x.strip()) - 1 for x in choice.split(",") if x.strip().isdigit()]
            for idx in indices:
                if 0 <= idx < len(server_names):
                    name = server_names[idx]
                    selected_servers[name] = discovered[name]
        except ValueError:
            console.print("[red]Invalid input. Skipping sync.[/red]")
            return

    if selected_servers:
        results = register_mcp(selected_servers, workspace_dir=workspace_dir)
        for res in results:
            console.print(res)
        console.print("[bold green]✓ MCP servers synced successfully![/bold green]")
