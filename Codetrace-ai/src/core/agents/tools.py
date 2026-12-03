"""
Codetrace Agent Tools: Shared core logic + OpenAI-compatible tool schemas.

The _impl functions contain the actual logic and can be called by
both the httpx-based agent (CLI) and the MCP server (IDE integration).
The LangChain @tool decorator has been replaced with plain JSON schemas.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# No LangChain here — the tool schemas further down are just plain dicts.

# Relative imports so IDEs resolve them correctly and don't flag missing imports.
from ..graph.builder import CodeGraph
from ...backend.vector_store import VectorStore
from ..database.sync_manager import SyncManager
from ..index_sync import wait_for_background_sync
from ..subprocess_utils import (
    resolve_system_binary as _resolve_system_binary,
    safe_subprocess_env as _safe_subprocess_env,
)
from .tool_schemas import create_anthropic_tool_schemas, create_tool_schemas
from .verify_gate import active_inspection_ledger
from .write_guard import (
    _BLOCKED_WRITE_DIRS,
    _BLOCKED_WRITE_EXTENSIONS,
    _BLOCKED_WRITE_FILENAMES,
    _WIN32_RESERVED_NAMES,
    _pending_writes,
    _validate_write_target,
    clear_pending_writes,
    dedupe_pending_writes,
    find_pending_write,
    get_pending_writes,
    propose_write_impl,
    replace_pending_writes,
    summarize_file_blast_radius,
    write_file_impl,
)

__all__ = [
    "_BLOCKED_WRITE_DIRS",
    "_BLOCKED_WRITE_EXTENSIONS",
    "_BLOCKED_WRITE_FILENAMES",
    "_WIN32_RESERVED_NAMES",
    "_pending_writes",
    "_validate_write_target",
    "analyze_impact_impl",
    "clear_pending_writes",
    "create_anthropic_tool_schemas",
    "create_tool_schemas",
    "dedupe_pending_writes",
    "dispatch_tool",
    "find_pending_write",
    "get_pending_writes",
    "get_symbol_relations_impl",
    "git_diff_impl",
    "grep_codebase_impl",
    "inspect_index_impl",
    "propose_write_impl",
    "read_file_impl",
    "replace_pending_writes",
    "search_codebase_impl",
    "summarize_file_blast_radius",
    "write_file_impl",
]




def search_codebase_impl(vector_store: VectorStore, query: str) -> str:
    """Search the indexed codebase for symbols semantically related to the query."""
    # If a background embedding job just started from a recent write, wait briefly
    # so semantic search never returns stale pre-edit vectors; 0ns when already idle.
    wait_for_background_sync(timeout=5.0)
    docs = vector_store.hybrid_search(query)
    if not docs:
        hint = inspect_index_impl(query=query, limit=20)
        return (
            "No semantic symbol results found.\n"
            "Use indexed file coverage below to refine your query:\n\n"
            f"{hint}"
        )

    blocks = []
    for i, doc in enumerate(docs, 1):
        file_path = doc.metadata.get("file_path", "unknown")
        symbol    = doc.metadata.get("qualified_name", doc.metadata.get("symbol_name", "unknown"))
        sym_type  = doc.metadata.get("type", "unknown")
        code      = doc.page_content

        blocks.append(
            f"--- Result {i} ---\n"
            f"File: {file_path}\n"
            f"Symbol: {symbol} ({sym_type})\n"
            f"Code:\n{code}\n"
        )
    return "\n".join(blocks)


def _resolve_symbol_or_error(graph: CodeGraph, symbol_id: str) -> tuple[str | None, str | None]:
    """
    Resolve a supplied symbol ID to one stored node ID.
    Returns (node_id, None) on success, or (None, message) when the ID is
    unknown or ambiguous so the tool can tell the model exactly what to retry.
    """
    matches = graph.resolve_symbol_id(symbol_id)
    if len(matches) == 1:
        return matches[0], None
    if not matches:
        return None, (
            f"Symbol '{symbol_id}' not found in the graph. Use the "
            "'filepath:qualified_name' form (e.g. 'src/app.py:Service.run'), "
            "or search_codebase to find the exact symbol."
        )
    shown = "\n".join(f"  - {m}" for m in matches[:15])
    more = f"\n  - ... and {len(matches) - 15} more" if len(matches) > 15 else ""
    return None, (
        f"Symbol '{symbol_id}' is ambiguous — {len(matches)} matches. "
        f"Retry with one of these IDs:\n{shown}{more}"
    )


def get_symbol_relations_impl(graph: CodeGraph, symbol_id: str) -> str:
    """Get structural relationships (callers + dependencies + owned methods) of a symbol."""
    symbol_id, error = _resolve_symbol_or_error(graph, symbol_id)
    if error:
        return error

    callers      = graph.get_callers(symbol_id)
    dependencies = graph.get_dependencies(symbol_id)
    owned        = graph.get_owned_methods(symbol_id)

    if not callers and not dependencies and not owned:
        return f"Symbol '{symbol_id}' is in the graph but has no callers or dependencies."

    lines = [f"Relations for: {symbol_id}\n"]
    if callers:
        lines.append("Called by:")
        for c in callers[:15]:
            lines.append(f"  ← {c}")
    if dependencies:
        lines.append("Calls / depends on:")
        for d in dependencies[:15]:
            lines.append(f"  → {d}")
    if owned:
        lines.append("Defines methods:")
        for m in owned[:20]:
            lines.append(f"  • {m}")
    return "\n".join(lines)


def read_file_impl(file_path: str, max_lines: int = 400, start_line: int = 1) -> str:
    """Read file contents from staged writes or the index DB snapshot."""
    # Safeguard against path traversal before consulting staged writes or index DB.
    p = Path(file_path)
    if not p.is_absolute():
        p = Path.cwd() / file_path
    root = Path.cwd().resolve()
    resolved = p.resolve()
    # Use is_relative_to (not str.startswith) so a sibling dir like
    # 'project-secret' can't pass the check for root 'project'.
    if not resolved.is_relative_to(root):
        return f"Blocked: cannot read outside project root ({root})"

    staged = find_pending_write(resolved)
    if staged is not None:
        snap = {
            "filepath": staged["file_path"],
            "content": staged["content"],
            "line_count": len(staged["content"].splitlines()),
            "is_truncated": False,
        }
        source_label = "staged pending write"
    else:
        db_dir = Path.cwd() / ".codetrace"
        if not db_dir.exists():
            return "Index DB not found. Run 'codetrace index .' first."

        try:
            sync = SyncManager(db_dir=str(db_dir))
            # Look the snapshot up by the SAME validated path used by the check
            # above — not the raw input. Snapshots are keyed by absolute path at
            # index time, so try that exact key first, then the project-relative
            # path (which get_file_snapshot matches on a directory boundary).
            snap = sync.get_file_snapshot(str(resolved)) or sync.get_file_snapshot(
                str(resolved.relative_to(root))
            )
        except Exception as e:
            return f"Error reading snapshot DB: {e}"
        source_label = "from index DB"

    if not snap:
        return (
            f"File not found in indexed snapshots: {file_path}. "
            "Re-index if this file is new or been removed."
        )

    lines = snap["content"].splitlines()
    try:
        max_lines = max(1, min(int(max_lines), 2000))
    except (TypeError, ValueError):
        max_lines = 400
    try:
        start_line = max(1, int(start_line))
    except (TypeError, ValueError):
        start_line = 1

    total_lines = len(lines)
    start_idx = min(start_line - 1, total_lines)
    end_idx = min(start_idx + max_lines, total_lines)
    selected = lines[start_idx:end_idx]

    try:
        rel_display = Path(snap["filepath"]).resolve().relative_to(root).as_posix()
    except ValueError:
        rel_display = Path(snap["filepath"]).as_posix()

    width = len(str(max(1, end_idx)))
    preview = "\n".join(
        f"{ln_no:>{width}} | {ln}"
        for ln_no, ln in enumerate(selected, start=start_idx + 1)
    )

    # Two independent truncations, both worth surfacing:
    #   snapshot_truncated  → the stored snapshot was capped at index time (size limit)
    #   output_truncated    → this read is capped to start_line..end_idx for context budget
    output_truncated = end_idx < total_lines or start_idx > 0
    range_info = (
        f"lines {start_idx + 1}-{end_idx} of {snap['line_count']}"
        if selected and output_truncated
        else f"{snap['line_count']} lines"
    )
    header = f"--- {rel_display} ({range_info}, {source_label}) ---\n"
    footer_lines = []
    if snap["is_truncated"]:
        footer_lines.append("... (snapshot truncated during indexing due to size limit)")
    if end_idx < total_lines:
        footer_lines.append(
            f"... (output truncated, showing lines {start_idx + 1}-{end_idx} of {total_lines}; "
            f"pass start_line={end_idx + 1} to read further)"
        )
    footer = f"\n{chr(10).join(footer_lines)}" if footer_lines else ""
    return header + preview + footer


def inspect_index_impl(query: str = "", limit: int = 50) -> str:
    """
    Inspect what is actually available in the index DB (file manifest + metadata).
    """
    db_dir = Path.cwd() / ".codetrace"
    if not db_dir.exists():
        return "Index DB not found. Run 'codetrace index .' first."

    try:
        sync = SyncManager(db_dir=str(db_dir))
        # Support both slash styles and simple glob-like inputs.
        normalized = (query or "").strip()
        variants = {normalized}
        if normalized:
            variants.add(normalized.replace("/", "\\"))
            variants.add(normalized.replace("\\", "/"))
            variants.add(normalized.strip("/\\"))
            if any(ch in normalized for ch in "*?[]"):
                variants.add(re.sub(r"[*?\[\]]", "", normalized).strip("/\\"))

        files = []
        seen = set()
        for q in [v for v in variants if v] or [""]:
            for fp in sync.list_indexed_files(query=q, limit=limit):
                if fp not in seen:
                    seen.add(fp)
                    files.append(fp)
                if len(files) >= max(1, min(limit, 1000)):
                    break
            if len(files) >= max(1, min(limit, 1000)):
                break
        project_root = sync.get_metadata("project_root", "unknown")
        supported_count = sync.get_metadata("supported_file_count", "unknown")
        tracked_count = sync.get_metadata("tracked_snapshot_count", "unknown")
    except Exception as e:
        return f"Error inspecting index DB: {e}"

    if not files:
        base = (
            "No indexed files found"
            if not query
            else f"No indexed files found matching '{query}'"
        )
        return (
            f"{base}.\n"
            f"Project root: {project_root}\n"
            f"Supported files indexed: {supported_count}\n"
            f"Tracked text snapshots: {tracked_count}"
        )

    lines = [
        "Index inspection (DB-only):",
        f"Project root: {project_root}",
        f"Supported files indexed: {supported_count}",
        f"Tracked text snapshots: {tracked_count}",
        f"Showing {len(files)} file(s):",
    ]
    lines.extend([f"- {fp}" for fp in files])
    return "\n".join(lines)


def analyze_impact_impl(graph: CodeGraph, symbol_id: str) -> str:
    """Find all downstream dependents of a symbol (blast radius)."""
    symbol_id, error = _resolve_symbol_or_error(graph, symbol_id)
    if error:
        return error

    dependents = graph.get_all_downstream_dependents(symbol_id)
    if not dependents:
        return (
            f"No downstream dependents found for '{symbol_id}' — "
            f"nothing in the index calls it."
        )

    lines = [f"Impact analysis for: {symbol_id}",
             f"Total affected symbols: {len(dependents)}\n"]

    current_depth = 0
    for dep in dependents:
        if dep["depth"] != current_depth:
            current_depth = dep["depth"]
            lines.append(f"\n── Depth {current_depth} ({'direct' if current_depth == 1 else 'transitive'}) ──")
        lines.append(f"  {dep['type']:>10}  {dep['symbol']}")
        lines.append(f"             in {dep['file']}")

    return "\n".join(lines)

def grep_codebase_impl(
    pattern: str,
    path_filter: str = "",
    is_regex: bool = False,
    case_sensitive: bool = True,
    max_results: int = 100,
) -> str:
    """Exact substring or regex search across indexed SQLite file snapshots."""
    if not pattern or not pattern.strip():
        return "Error: 'pattern' cannot be empty."

    db_dir = Path.cwd() / ".codetrace"
    if not db_dir.exists():
        return "Index DB not found. Run 'codetrace index .' first."

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        compiled = re.compile(pattern if is_regex else re.escape(pattern), flags)
    except re.error as e:
        return f"Invalid regex pattern '{pattern}': {e}. Retry with is_regex=false for literal search."

    try:
        sync = SyncManager(db_dir=str(db_dir))
        root = Path.cwd().resolve()
        literal_hint = pattern if (not is_regex and case_sensitive) else ""
        rows = sync.iter_snapshots_for_grep(
            path_filter=path_filter,
            literal_hint=literal_hint,
        )
    except Exception as e:
        return f"Error searching snapshot DB: {e}"

    matches: list[str] = []
    total_matches = 0
    matched_files = 0

    for filepath, content in rows:
        file_had_match = False
        # Display clean project-relative POSIX path for citations (e.g. src/core/agents/tools.py:82)
        try:
            rel_path = Path(filepath).resolve().relative_to(root).as_posix()
        except ValueError:
            rel_path = Path(filepath).as_posix()

        for line_no, line in enumerate(content.splitlines(), start=1):
            if compiled.search(line):
                total_matches += 1
                file_had_match = True
                if len(matches) < max_results:
                    snippet = line.strip()
                    if len(snippet) > 240:
                        snippet = snippet[:240] + "…"
                    matches.append(f"{rel_path}:{line_no}: {snippet}")
        if file_had_match:
            matched_files += 1

    if not matches:
        scope = f" in '{path_filter}'" if path_filter else ""
        return f"No matches found for '{pattern}'{scope} in indexed snapshots."

    header = (
        f"Grep results for '{pattern}' — {total_matches} match(es) across {matched_files} file(s):\n"
    )
    footer = ""
    if total_matches > max_results:
        footer = (
            f"\n... (showing first {max_results} of {total_matches} matches; "
            f"narrow with 'path_filter' or a more specific pattern)"
        )
    return header + "\n".join(matches) + footer

def git_diff_impl(target: str = "HEAD") -> str:
    """Run git diff on the project (cwd) and return the output.

    Always scoped to the current project directory — there is deliberately no
    caller- or model-supplied path, so git can't be pointed outside the project.

    target can be:
      - "HEAD"       → all uncommitted changes (staged + unstaged)
      - "--staged"   → staged changes
      - "HEAD~1"     → diff from last commit
      - a branch name → diff against that branch
    """
    try:
        git_bin = _resolve_system_binary("git")
        if not git_bin:
            return "git is not installed or not in PATH."

        cmd = [
            git_bin,
            "-c", "core.fsmonitor=false",
            "-C", str(Path.cwd().resolve()),
            "diff",
            "--no-ext-diff",
        ]

        # Block malicious flag injections.
        if target != "--staged" and target.startswith("-"):
            return f"Blocked: invalid git diff target '{target}'"

        # The revision goes BEFORE "--". Anything after "--" is a pathspec, so
        # `git diff -- HEAD` would filter to a file named "HEAD" and always come
        # back empty. The trailing "--" also stops git from guessing whether an
        # ambiguous target is a path.
        cmd.append(target)
        cmd.append("--")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            env=_safe_subprocess_env(),
        )
        if result.returncode != 0:
            return f"git diff failed: {result.stderr.strip()}"

        diff = result.stdout.strip()
        if not diff:
            return "No changes found."

        # Limit output length to prevent context flooding.
        lines = diff.splitlines()
        if len(lines) > 300:
            return "\n".join(lines[:300]) + f"\n\n... (truncated, {len(lines)} total lines)"
        return diff

    except subprocess.TimeoutExpired:
        return "git diff timed out."
    except FileNotFoundError:
        return "git is not installed or not in PATH."



def dispatch_tool(
    tool_name: str,
    tool_args: dict,
    vector_store: VectorStore,
    graph: CodeGraph,
) -> str:
    """
    Run a tool by name, routing to its _impl function and returning the string
    it produces. Same job the old LangChain @tool closures did, minus the framework.
    """
    def _propose_write_with_radius() -> str:
        result = propose_write_impl(tool_args["file_path"], tool_args["content"], graph=graph)
        if not result.startswith("Proposed:"):
            return result
        # Tack the blast radius onto the result so the model sees the dependent
        # files and can propose their edits in the same turn instead of one by one.
        try:
            radius = summarize_file_blast_radius(graph, tool_args["file_path"])
            if radius:
                result = f"{result}\n\n{radius}"
        except Exception:
            pass
        return result

    dispatchers = {
        "search_codebase":      lambda: search_codebase_impl(vector_store, tool_args["query"]),
        "get_symbol_relations": lambda: get_symbol_relations_impl(graph, tool_args["symbol_id"]),
        "read_file":            lambda: read_file_impl(
            tool_args["file_path"],
            tool_args.get("max_lines", 400),
            tool_args.get("start_line", 1),
        ),
        "inspect_index":        lambda: inspect_index_impl(tool_args.get("query", ""), tool_args.get("limit", 50)),
        "analyze_impact":       lambda: analyze_impact_impl(graph, tool_args["symbol_id"]),
        "write_file":           _propose_write_with_radius,
        "git_diff":             lambda: git_diff_impl(tool_args.get("target", "HEAD")),
        "grep_codebase":        lambda: grep_codebase_impl(
                    pattern=tool_args["pattern"],
                    path_filter=tool_args.get("path_filter", ""),
                    is_regex=bool(tool_args.get("is_regex", False)),
                    case_sensitive=bool(tool_args.get("case_sensitive", True)),
        ),
    }

    dispatcher = dispatchers.get(tool_name)
    if dispatcher is None:
        return f"Unknown tool: {tool_name}"

    try:
        out = dispatcher()
        ledger = active_inspection_ledger()
        if ledger is not None and tool_name != "write_file":
            ledger.record_tool_observation(tool_name, tool_args, out, Path.cwd().resolve(), graph=graph)
        return out
    except Exception as e:
        return f"Tool '{tool_name}' failed: {e}"
