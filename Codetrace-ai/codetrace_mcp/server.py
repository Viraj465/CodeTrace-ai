"""
Codetrace MCP Server: Exposes codebase analysis tools to AI-powered IDEs
(Cursor, VS Code, Claude Desktop, Windsurf, etc.) via the Model Context Protocol.

It leans on the exact same core logic as the CLI agent — nothing is duplicated.

Usage:
    python codetrace_mcp/server.py                          # stdio (for IDE integration)
    python codetrace_mcp/server.py --project /path/to/repo  # specify project root
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional

# This file is an entry-point script, not part of the src/ package. It runs with
# the project root on sys.path (from the pyproject scripts entry or direct
# invocation), so the absolute 'src.*' imports below are deliberate. Don't switch
# them to relative imports — those only work from inside a package.
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config import configure_quiet_runtime
from src.constants import CHROMA_SUBDIR, CODETRACE_DIR_NAME, GRAPH_DB_FILENAME

configure_quiet_runtime()

try:
    from mcp.server.fastmcp import FastMCP as MCPServer
except ImportError:
    from mcp.server import MCPServer

from src.core.agents.tools import (
    search_codebase_impl,
    inspect_index_impl,
    get_symbol_relations_impl,
    read_file_impl,
    analyze_impact_impl,
    write_file_impl,
    git_diff_impl,
    grep_codebase_impl,
    summarize_file_blast_radius,
)
from src.core.agents.verify_gate import (
    InspectionLedger,
    compute_file_risk,
    external_dependents_for_file,
    validate_ast_syntax,
    validate_local_relative_imports,
)
from src.core.agents.write_guard import _validate_structured_content, _validate_write_target
from src.core.constraints import check_write_constraints
from src.backend.vector_store import VectorStore, VectorStoreConfig
from src.core.database.sync_manager import SyncManager
from src.core.graph.builder import CodeGraph

logger = logging.getLogger("codetrace.mcp")


# Set once at startup and reused for the life of the server.
vector_store: Optional[VectorStore] = None
graph: Optional[CodeGraph] = None
mcp_ledger = InspectionLedger()

# The MCP server itself.
app = MCPServer("codetrace")


@app.tool(
    description=(
        "Search the indexed codebase for code symbols semantically "
        "related to the query. Returns matching code snippets with "
        "file paths and symbol names."
    )
)
def search_codebase(query: str) -> str:
    """Search the indexed codebase for code symbols semantically related to the query."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    return search_codebase_impl(vector_store, query)


@app.tool(
    description=(
        "Inspect index DB coverage and list indexed files. "
        "Use before architecture analysis to confirm available evidence."
    )
)
def inspect_index(query: str = "", limit: int = 50) -> str:
    """Inspect index DB coverage and list indexed files."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    return inspect_index_impl(query=query, limit=limit)


@app.tool(
    description=(
        "Get structural relationships of a code symbol: what calls it "
        "and what it depends on. Symbol ID format: 'filepath:qualified_name'."
    )
)
def get_symbol_relations(symbol_id: str) -> str:
    """Get structural relationships of a code symbol: what calls it and what it depends on."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    out = get_symbol_relations_impl(graph, symbol_id)
    mcp_ledger.record_tool_observation("get_symbol_relations", {"symbol_id": symbol_id}, out, Path.cwd().resolve(), graph=graph)
    return out


@app.tool(
    description=(
        "Read the full contents of a source file by path. "
        "Use when you need imports, constants, or full file context."
    )
)
def read_file(file_path: str, max_lines: int = 400, start_line: int = 1) -> str:
    """Read numbered snapshot lines from a source file by path."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    out = read_file_impl(file_path, max_lines, start_line)
    mcp_ledger.record_tool_observation("read_file", {"file_path": file_path}, out, Path.cwd().resolve(), graph=graph)
    return out


@app.tool(
    description=(
        "Find all downstream dependents of a symbol — the blast radius "
        "if this symbol changes. Returns affected symbols by depth."
    )
)
def analyze_impact(symbol_id: str) -> str:
    """Find all downstream dependents of a symbol (blast radius)."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    out = analyze_impact_impl(graph, symbol_id)
    mcp_ledger.record_tool_observation("analyze_impact", {"symbol_id": symbol_id}, out, Path.cwd().resolve(), graph=graph)
    return out


@app.tool(
    description=(
        "Search indexed file snapshots for exact substrings or regex patterns."
    )
)
def grep_codebase(
    pattern: str,
    path_filter: str = "",
    is_regex: bool = False,
    case_sensitive: bool = True,
) -> str:
    """Search indexed file snapshots for exact substrings or regex patterns."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    return grep_codebase_impl(
        pattern=pattern,
        path_filter=path_filter,
        is_regex=is_regex,
        case_sensitive=case_sensitive,
    )


@app.tool(
    description=(
        "Verify a proposed file edit against constraints, Tree-sitter syntax, "
        "relative imports, and session blast-radius inspection before writing."
    )
)
def verify_edit(file_path: str, content: str) -> str:
    """Run deterministic Verify-Before-Write checks without modifying disk."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    root = Path.cwd().resolve()
    try:
        resolved = _validate_write_target(file_path, str(root))
    except ValueError as e:
        return str(e)
    for err in (
        check_write_constraints(resolved, content, root),
        _validate_structured_content(resolved, content),
        validate_ast_syntax(resolved, content),
        validate_local_relative_imports(resolved, content, root),
        mcp_ledger.check_before_write(resolved, root, graph=graph),
    ):
        if err:
            return err
    try:
        rel_posix = resolved.relative_to(root).as_posix()
    except ValueError:
        rel_posix = resolved.name
    is_new = not resolved.exists()
    deps = external_dependents_for_file(graph, rel_posix, root)
    risk = compute_file_risk(rel_posix, is_new, deps)
    return (
        f"VERIFIED_EDIT: '{rel_posix}' passed AST, constraint, import, and "
        f"blast-radius checks (risk={risk['level'].upper()})."
    )


@app.tool(
    description=(
        "Write content to a file, creating it if needed or overwriting. "
        "Use for bug fixes, refactoring, or generating new files."
    )
)
def write_file(file_path: str, content: str) -> str:
    """Write content to a file, creating it if needed or overwriting."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    root = Path.cwd().resolve()
    if os.getenv("CODETRACE_MCP_ENFORCE_INSPECT", "").strip().lower() in {"1", "true", "yes"}:
        try:
            resolved = _validate_write_target(file_path, str(root))
        except ValueError as e:
            return str(e)
        gate_err = mcp_ledger.check_before_write(resolved, root, graph=graph)
        if gate_err:
            return gate_err
    result = write_file_impl(
        file_path,
        content,
        project_root=str(root),
        graph=graph,
        vector_store=vector_store,
    )
    if result.startswith("Successfully wrote"):
        try:
            radius = summarize_file_blast_radius(graph, file_path)
            if radius:
                result = f"{result}\n\n{radius}"
        except Exception:
            pass
    return result


@app.tool(
    description=(
        "Show git diff for the project. Use for PR reviews or "
        "understanding recent changes."
    )
)
def git_diff(target: str = "HEAD") -> str:
    """Show git diff for the project."""
    if vector_store is None or graph is None:
        return "Error: Codetrace server not initialized. Index a project first."
    return git_diff_impl(target)


def _init_stores(project_path: str) -> None:
    """Load VectorStore and CodeGraph from an indexed project."""
    global vector_store, graph, mcp_ledger
    mcp_ledger = InspectionLedger()

    resolved_path = Path(project_path).resolve()
    db_dir = resolved_path / CODETRACE_DIR_NAME
    if not db_dir.exists():
        logger.error("No .codetrace directory found at %s", db_dir)
        logger.error("Run 'codetrace index .' on the project first.")
        sys.exit(1)

    os.chdir(resolved_path)

    logger.info("Loading Codetrace stores from: %s", db_dir)

    fast_mode = False
    try:
        fast_mode = bool(SyncManager(db_dir=str(db_dir)).get_metadata("fast_mode", False))
    except Exception:
        fast_mode = False

    vs_config = VectorStoreConfig(
        persist_dir=str(db_dir / CHROMA_SUBDIR),
        use_reranker=not fast_mode,
    )
    vector_store = VectorStore(config=vs_config)

    graph = CodeGraph()
    graph.db_path = db_dir / GRAPH_DB_FILENAME
    graph._init_db()
    graph.load_from_db()

    node_count = graph.direct_graph.number_of_nodes()
    logger.info("MCP server ready — %d symbols indexed.", node_count)


async def main(project_path: str = ".") -> None:
    """Run the Codetrace MCP server over stdio."""
    _init_stores(project_path)
    await app.run_stdio_async()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Codetrace MCP Server")
    parser.add_argument(
        "--project", "-p",
        default=".",
        help="Path to the indexed project (must contain .codetrace/)",
    )
    args = parser.parse_args()

    import asyncio
    asyncio.run(main(args.project))
