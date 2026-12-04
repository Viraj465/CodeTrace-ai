"""Write target validation, constrained file writes, diff proposals, and blast radius."""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import Optional

from ...backend.vector_store import VectorStore
from ...constants import (
    BLOCKED_WRITE_DIRS as _BLOCKED_WRITE_DIRS,
    BLOCKED_WRITE_EXTENSIONS as _BLOCKED_WRITE_EXTENSIONS,
    BLOCKED_WRITE_FILENAMES as _BLOCKED_WRITE_FILENAMES,
    WIN32_RESERVED_NAMES as _WIN32_RESERVED_NAMES,
)
from ..constraints import check_write_constraints
from ..graph.builder import CodeGraph
from ..index_sync import sync_written_files
from .verify_gate import (
    active_inspection_ledger,
    validate_ast_syntax,
    validate_local_relative_imports,
)


def _validate_write_target(file_path: str, project_root: Optional[str]) -> Path:
    """
    Resolve and validate a write target against ``project_root`` (or CWD if None).

    Enforces strict project containment (including symlink escape checks),
    blocks NTFS trailing space/dot normalization tricks, Alternate Data Streams,
    Win32 reserved device names, sensitive VCS/IDE/secret paths at any depth,
    and executable or private-key/certificate file extensions.
    """
    if not file_path or not isinstance(file_path, str):
        raise ValueError("Blocked: invalid file path")
    if any(ord(c) < 32 or ord(c) == 127 for c in file_path):
        raise ValueError("Blocked: invalid control characters in file path")

    root_resolved = Path(project_root).resolve() if project_root else Path.cwd().resolve()

    raw = Path(file_path)
    if raw.drive and not raw.is_absolute():
        raise ValueError("Blocked: drive-relative file path is not allowed")

    raw_rel_parts = raw.parts[1:] if raw.anchor else raw.parts
    # Split on both '/' and '\' so Windows-style backslash paths (e.g.
    # ".git.\hooks\pre-commit") are inspected segment-by-segment on POSIX too.
    raw_segments = [
        seg
        for part in raw_rel_parts
        for seg in part.replace("\\", "/").split("/")
        if seg
    ]
    for part in raw_segments:
        if ":" in part:
            raise ValueError(f"Blocked: alternate data stream / colon not allowed in path ({part})")
        if part not in (".", "..") and part != part.rstrip(". "):
            raise ValueError(f"Blocked: trailing space or dot not allowed in path component ({part!r})")

    candidate = raw if raw.is_absolute() else (root_resolved / raw)

    if candidate.is_symlink():
        raise ValueError("Blocked: cannot write through symlink")

    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Blocked: cannot write outside project root ({root_resolved})")

    cur = candidate.parent
    while True:
        try:
            if cur == root_resolved or not cur.is_relative_to(root_resolved):
                break
        except ValueError:
            break
        if cur.is_symlink():
            raise ValueError("Blocked: cannot write through symlink directory")
        if cur.parent == cur:
            break
        cur = cur.parent

    rel = resolved.relative_to(root_resolved)
    if not rel.parts:
        raise ValueError("Blocked: invalid target file path")

    rel_segments = [
        seg
        for part in rel.parts
        for seg in part.replace("\\", "/").split("/")
        if seg
    ]
    for part in rel_segments:
        if ":" in part:
            raise ValueError(f"Blocked: alternate data stream / colon not allowed in path ({part})")
        if part != part.rstrip(". "):
            raise ValueError(f"Blocked: trailing space or dot not allowed in path component ({part!r})")
        stem = part.rstrip(". ").split(".", 1)[0].upper()
        if stem in _WIN32_RESERVED_NAMES:
            raise ValueError(f"Blocked: reserved Windows device name in path ({part})")

    rel_parts = [part.rstrip(". ").lower() for part in rel_segments]
    leaf_name = rel_segments[-1] if rel_segments else resolved.name
    name = leaf_name.rstrip(". ").lower()
    suffix = Path(name).suffix.lower()

    if any(
        part in _BLOCKED_WRITE_DIRS or part == ".env" or part.startswith(".env.")
        for part in rel_parts
    ):
        raise ValueError(f"Blocked: cannot write to protected path ({rel.as_posix()})")

    if name in _BLOCKED_WRITE_FILENAMES or name.startswith("id_rsa") or name.startswith("id_ed25519"):
        raise ValueError(f"Blocked: cannot write to protected file ({leaf_name})")

    if suffix in _BLOCKED_WRITE_EXTENSIONS:
        raise ValueError(f"Blocked: cannot write protected/binary file ({suffix})")

    return resolved


def _validate_structured_content(resolved: Path, content: str) -> Optional[str]:
    """Validate syntax and basic structure for JSON and Jupyter notebook files."""
    suffix = resolved.suffix.lower()
    if suffix not in {".json", ".ipynb"}:
        return None

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        lines = content.splitlines()
        snippet_hint = ""
        if 1 <= exc.lineno <= len(lines):
            bad_line = lines[exc.lineno - 1].strip()
            if len(bad_line) > 120:
                bad_line = bad_line[:117] + "..."
            snippet_hint = f" near {bad_line!r}"
        return (
            f"Blocked: invalid JSON in {resolved.name} at line {exc.lineno}, "
            f"column {exc.colno} ({exc.msg}){snippet_hint}. "
            f"Fix the JSON syntax/escaping and call write_file again."
        )

    if suffix == ".ipynb":
        nbformat = parsed.get("nbformat") if isinstance(parsed, dict) else None
        cells = parsed.get("cells") if isinstance(parsed, dict) else None
        if (
            not isinstance(parsed, dict)
            or not isinstance(nbformat, int)
            or isinstance(nbformat, bool)
            or not isinstance(cells, list)
        ):
            return (
                f"Blocked: invalid Jupyter notebook structure in {resolved.name} "
                "(expected top-level object with integer 'nbformat' and list 'cells')."
            )
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict):
                return (
                    f"Blocked: invalid Jupyter notebook structure in {resolved.name} "
                    f"at cell {idx} (expected JSON object)."
                )
            if cell.get("cell_type") not in {"code", "markdown", "raw"}:
                return (
                    f"Blocked: invalid Jupyter notebook structure in {resolved.name} "
                    f"at cell {idx} (invalid or missing 'cell_type')."
                )
            source = cell.get("source")
            valid_source = isinstance(source, str) or (
                isinstance(source, list) and all(isinstance(part, str) for part in source)
            )
            if not valid_source:
                return (
                    f"Blocked: invalid Jupyter notebook structure in {resolved.name} "
                    f"at cell {idx} ('source' must be a str or list of str)."
                )

    return None


def write_file_impl(
    file_path: str,
    content: str,
    project_root: str | None = None,
    graph: Optional[CodeGraph] = None,
    vector_store: Optional[VectorStore] = None,
    sync_index: bool = True,
    background_sync: bool = True,
) -> str:
    """Write content to a file, enforce constraints, and sync the .codetrace index."""
    try:
        resolved = _validate_write_target(file_path, project_root)
    except ValueError as e:
        return str(e)

    root_resolved = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    violation = check_write_constraints(resolved, content, root_resolved)
    if violation:
        return violation

    structured_err = _validate_structured_content(resolved, content)
    if structured_err:
        return structured_err

    ast_err = validate_ast_syntax(resolved, content)
    if ast_err:
        return ast_err

    staged_paths = [w["file_path"] for w in _pending_writes]
    imp_err = validate_local_relative_imports(resolved, content, root_resolved, staged_paths=staged_paths)
    if imp_err:
        return imp_err

    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
    except Exception as e:
        return f"Error writing file: {e}"

    if sync_index:
        try:
            sync_written_files(
                [resolved],
                project_root=root_resolved,
                graph=graph,
                vector_store=vector_store,
                background=background_sync,
            )
        except Exception as sync_err:
            return (
                f"Successfully wrote {len(content)} characters to {resolved} "
                f"(warning: index sync failed: {sync_err})"
            )

    return f"Successfully wrote {len(content)} characters to {resolved}"


_pending_writes: list[dict] = []


def _canonical_write_key(path: str | Path) -> str:
    """Return a normalized case-folded path key for deduplicating queued writes."""
    return os.path.normcase(str(Path(path).resolve()))


def dedupe_pending_writes(pending: list[dict]) -> list[dict]:
    """Collapse multiple proposals for the same file path, keeping the latest content."""
    by_key: dict[str, dict] = {}
    order: list[str] = []
    for item in pending:
        key = _canonical_write_key(item["file_path"])
        if key not in by_key:
            order.append(key)
        by_key[key] = item
    return [by_key[k] for k in order]


def get_pending_writes() -> list[dict]:
    """Return all queued write proposals."""
    return list(_pending_writes)


def find_pending_write(path: str | Path) -> Optional[dict]:
    """Look up a staged write proposal matching ``path``, if any."""
    key = _canonical_write_key(path)
    for item in reversed(_pending_writes):
        if _canonical_write_key(item["file_path"]) == key:
            return dict(item)
    return None


def clear_pending_writes() -> None:
    """Clear the pending writes queue."""
    _pending_writes.clear()


def replace_pending_writes(pending: list[dict]) -> None:
    """Replace pending write queue (used for batch processing across turns)."""
    deduped = dedupe_pending_writes(pending)
    _pending_writes.clear()
    _pending_writes.extend(deduped)


def propose_write_impl(
    file_path: str,
    content: str,
    graph: Optional[CodeGraph] = None,
) -> str:
    """Generate a diff preview and queue the write for user confirmation."""
    try:
        resolved = _validate_write_target(file_path, None)
    except ValueError as e:
        return str(e)

    root_resolved = Path.cwd().resolve()
    violation = check_write_constraints(resolved, content, root_resolved)
    if violation:
        return violation

    structured_err = _validate_structured_content(resolved, content)
    if structured_err:
        return structured_err

    ast_err = validate_ast_syntax(resolved, content)
    if ast_err:
        return ast_err

    staged_paths = [w["file_path"] for w in _pending_writes]
    imp_err = validate_local_relative_imports(resolved, content, root_resolved, staged_paths=staged_paths)
    if imp_err:
        return imp_err

    ledger = active_inspection_ledger()
    if ledger is not None:
        gate_err = ledger.check_before_write(resolved, root_resolved, graph=graph)
        if gate_err:
            return gate_err

    if resolved.exists() and resolved.is_file():
        try:
            old_content = resolved.read_text(encoding="utf-8", errors="replace")
        except Exception:
            old_content = ""
    else:
        old_content = ""

    old_lines = old_content.splitlines(keepends=True)
    new_lines = content.splitlines(keepends=True)
    diff = list(difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{resolved.name}",
        tofile=f"b/{resolved.name}",
        lineterm="",
    ))

    is_new = not resolved.exists()
    entry = {
        "file_path": str(resolved),
        "content": content,
        "diff": diff,
        "is_new_file": is_new,
    }

    additions = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    deletions = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))

    target_key = _canonical_write_key(resolved)
    existing_idx = next(
        (i for i, item in enumerate(_pending_writes) if _canonical_write_key(item["file_path"]) == target_key),
        None,
    )
    if existing_idx is not None:
        if _pending_writes[existing_idx].get("content") == content:
            if is_new:
                return (
                    f"Proposed: CREATE new file {resolved.name} ({len(content)} chars) "
                    f"is already staged in the review queue — do not call write_file for "
                    f"{resolved.name} again; user confirmation runs after your response ends."
                )
            return (
                f"Proposed: MODIFY {resolved.name} (+{additions} -{deletions} lines) "
                f"is already staged in the review queue — do not call write_file for "
                f"{resolved.name} again; user confirmation runs after your response ends."
            )
        _pending_writes[existing_idx] = entry
    else:
        _pending_writes.append(entry)

    if is_new:
        return (
            f"Proposed: CREATE new file {resolved.name} ({len(content)} chars). "
            f"Staged for user review after this turn (do not re-write unless changing content)."
        )

    return (
        f"Proposed: MODIFY {resolved.name} (+{additions} -{deletions} lines). "
        f"Staged for user review after this turn (do not re-write unless changing content)."
    )


def summarize_file_blast_radius(graph: CodeGraph, file_path: str, max_files: int = 12) -> str:
    """List other files whose symbols transitively depend on ``file_path``'s symbols."""
    target = Path(file_path).as_posix().lstrip("./")

    affected: dict[str, int] = {}
    matched_any = False
    for node_id, data in graph.direct_graph.nodes(data=True):
        node_file = data.get("file", "")
        if not node_file:
            continue
        node_posix = Path(node_file).as_posix()
        if not (node_posix == target or node_posix.endswith(f"/{target}")):
            continue
        matched_any = True
        for dep in graph.get_all_downstream_dependents(node_id):
            dep_file = dep.get("file")
            if dep_file and Path(dep_file).as_posix() != node_posix:
                affected[dep_file] = affected.get(dep_file, 0) + 1

    if not matched_any:
        return ""
    if not affected:
        return "Blast radius: no downstream dependent files found for this file."

    ranked = sorted(affected.items(), key=lambda kv: (-kv[1], kv[0]))
    lines = ["Blast radius — dependent files that may also need coordinated edits:"]
    for f, count in ranked[:max_files]:
        lines.append(f"  - {f} ({count} dependent symbol(s))")
    if len(ranked) > max_files:
        lines.append(f"  - ... and {len(ranked) - max_files} more file(s)")
    lines.append(
        "Review each with analyze_impact / get_symbol_relations and, if they "
        "need changes, propose write_file for them in THIS batch."
    )
    return "\n".join(lines)
