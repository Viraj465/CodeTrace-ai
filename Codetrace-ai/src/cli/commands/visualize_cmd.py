"""Interactive HTML architecture visualization CLI command and data builder."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.panel import Panel

from ...config import get_project_db_dir
from ...constants import GRAPH_DB_FILENAME

if TYPE_CHECKING:
    from ...core.graph.builder import CodeGraph


def _build_viz_data(graph: "CodeGraph", target_dir: Path) -> dict:
    """Pull folder-level architecture nodes, files, and call edges out of ``graph``."""
    resolved_root = target_dir.resolve()
    files_map: dict[str, dict] = {}
    folders_map: dict[str, dict] = {}

    for node_id, data in graph.direct_graph.nodes(data=True):
        n_type = data.get("type", "unknown")
        n_file = data.get("file", "")
        if not n_file:
            continue

        try:
            rel_path = str(Path(n_file).resolve().relative_to(resolved_root))
        except ValueError:
            rel_path = Path(n_file).name
        rel_path = rel_path.replace("\\", "/")

        parts = rel_path.rsplit("/", 1)
        if len(parts) == 2:
            folder, file_name = parts
        else:
            folder, file_name = "(root)", parts[0]

        symbol_name = node_id.rsplit(":", 1)[-1] if ":" in node_id else node_id

        if rel_path not in files_map:
            files_map[rel_path] = {"folder": folder, "name": file_name, "symbols": []}
        files_map[rel_path]["symbols"].append({
            "id": node_id,
            "name": symbol_name,
            "type": n_type,
        })

        if folder not in folders_map:
            folders_map[folder] = {"files": set(), "types": {}}
        folders_map[folder]["files"].add(rel_path)
        folders_map[folder]["types"][n_type] = folders_map[folder]["types"].get(n_type, 0) + 1

    folder_edges_map: dict[tuple[str, str], dict] = {}

    for src, tgt, data in graph.direct_graph.edges(data=True):
        if data.get("relation") != "calls":
            continue

        src_file = graph.direct_graph.nodes.get(src, {}).get("file", "")
        tgt_file = graph.direct_graph.nodes.get(tgt, {}).get("file", "")
        if not src_file or not tgt_file or src_file == tgt_file:
            continue

        try:
            src_rel = str(Path(src_file).resolve().relative_to(resolved_root)).replace("\\", "/")
            tgt_rel = str(Path(tgt_file).resolve().relative_to(resolved_root)).replace("\\", "/")
        except ValueError:
            continue

        src_parts = src_rel.rsplit("/", 1)
        tgt_parts = tgt_rel.rsplit("/", 1)
        src_folder = src_parts[0] if len(src_parts) == 2 else "(root)"
        tgt_folder = tgt_parts[0] if len(tgt_parts) == 2 else "(root)"
        if src_folder == tgt_folder:
            continue

        key = (src_folder, tgt_folder)
        if key not in folder_edges_map:
            folder_edges_map[key] = {"weight": 0, "calls": []}
        folder_edges_map[key]["weight"] += 1

        if len(folder_edges_map[key]["calls"]) < 25:
            src_name = src.rsplit(":", 1)[-1] if ":" in src else src
            tgt_name = tgt.rsplit(":", 1)[-1] if ":" in tgt else tgt
            folder_edges_map[key]["calls"].append({
                "sourceName": src_name,
                "targetName": tgt_name,
                "sourceFile": src_parts[-1],
                "targetFile": tgt_parts[-1],
            })

    folders_list = []
    for fid, info in sorted(folders_map.items()):
        symbol_count = sum(info["types"].values())
        dominant = max(info["types"], key=info["types"].get) if info["types"] else "unknown"
        folders_list.append({
            "id": fid,
            "name": fid,
            "fileCount": len(info["files"]),
            "symbolCount": symbol_count,
            "types": info["types"],
            "dominantType": dominant,
        })

    edges_list = [
        {"source": src, "target": tgt, "weight": info["weight"], "calls": info["calls"]}
        for (src, tgt), info in folder_edges_map.items()
    ]
    files_list = [
        {"path": p, "folder": info["folder"], "name": info["name"], "symbols": info["symbols"]}
        for p, info in sorted(files_map.items())
    ]

    return {
        "projectName": target_dir.name,
        "folders": folders_list,
        "folderEdges": edges_list,
        "files": files_list,
        "totalSymbols": sum(f["symbolCount"] for f in folders_list),
        "totalFiles": len(files_map),
        "totalFolders": len(folders_map),
        "totalConnections": sum(e["weight"] for e in edges_list),
    }


def register(app: typer.Typer) -> None:
    """Register the ``visualize`` command onto ``app``."""

    @app.command()
    def visualize(path: str = typer.Argument(".", help="Target directory")):
        """Export the code dependency graph as an interactive HTML visualization."""
        from .. import main as main_mod
        from ..visualization_template import render as render_viz

        console = main_mod.console
        main_mod.print_banner()
        target_dir = main_mod.get_project_root(path)
        db_dir = get_project_db_dir(target_dir)

        if not db_dir.exists():
            console.print(
                "[red]Error: Not a Codetrace repository. Run 'codetrace init' and 'codetrace index .' first.[/red]"
            )
            raise typer.Exit(1)

        with console.status("[bold cyan]Loading graph...", spinner="point"):
            from ...core.graph.builder import CodeGraph

            graph = CodeGraph()
            graph.db_path = db_dir / GRAPH_DB_FILENAME
            graph._init_db()
            graph.load_from_db()

        node_count = graph.direct_graph.number_of_nodes()
        edge_count = graph.direct_graph.number_of_edges()
        if node_count == 0:
            console.print("[yellow]Graph is empty. Run 'codetrace index .' first.[/yellow]")
            return

        with console.status("[bold cyan]Generating interactive visualization...", spinner="dots"):
            viz_data = _build_viz_data(graph, target_dir)
            html = render_viz(viz_data)
            output_path = db_dir / "graph_visualization.html"
            output_path.write_text(html, encoding="utf-8")

        cross_calls = viz_data["totalConnections"]
        folder_count = viz_data["totalFolders"]

        console.print(
            Panel(
                f"[green]Graph exported successfully![/green]\n\n"
                f"Nodes: [bold]{node_count}[/bold]  |  Edges: [bold]{edge_count}[/bold]\n"
                f"Folders: [bold]{folder_count}[/bold]  |  Cross-folder calls: [bold]{cross_calls}[/bold]\n\n"
                f"Open in browser: [bold cyan]{output_path}[/bold cyan]\n\n"
                f"[bold]Interactions:[/bold]\n"
                f"  [dim]Hover[/dim]  folder \u2192 highlight connections & show breakdown\n"
                f"  [dim]Hover[/dim]  edge \u2192 see which functions call each other\n"
                f"  [dim]Click[/dim]  folder \u2192 open detail sidebar (files, symbols, deps)\n"
                f"  [dim]Search[/dim] \u2192 find symbols and highlight their folder\n"
                f"  [dim]Drag[/dim]   \u2192 rearrange layout  |  [dim]Scroll[/dim] \u2192 zoom",
                title="Code Architecture Visualization",
                border_style="cyan",
            )
        )
