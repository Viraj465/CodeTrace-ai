"""Deterministic Verify-Before-Write checks, risk scoring, and session inspection ledger."""

from __future__ import annotations

import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from ...constants import LANGUAGE_MODULES
from ...file_extension import EXTENSIONS_MAP

_parser_lock = threading.Lock()
_cached_parser: Any = None

_PY_REL_IMPORT_RE = re.compile(r"^\s*from\s+(\.+[A-Za-z0-9_.]*)\s+import\s+", re.MULTILINE)
_JS_REL_IMPORT_RE = re.compile(
    r"""(?:import\s+[^'"]*?from\s+|require\s*\(\s*)['"](\.\.?/[^'"]+)['"]""",
    re.MULTILINE,
)
_NON_CODE_JS_EXTS = frozenset({".css", ".scss", ".sass", ".less", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".woff", ".woff2"})
_JS_CODE_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json")
_SENSITIVE_PATH_TOKENS = ("auth", "security", "crypto", "secret", "permission", "token", "write_guard", "constraints")

_ACTIVE_LEDGER: ContextVar[Optional["InspectionLedger"]] = ContextVar(
    "codetrace_active_inspection_ledger", default=None
)


def _get_code_parser():
    """Lazy-initialize CodeParser so importing verify_gate stays fast."""
    global _cached_parser
    if _cached_parser is None:
        with _parser_lock:
            if _cached_parser is None:
                from ..parser.parser import CodeParser

                _cached_parser = CodeParser()
    return _cached_parser


def _find_first_syntax_error(root_node: Any) -> Any:
    """Breadth/depth search for the earliest syntax error or missing node."""
    stack = [root_node]
    fallback = None
    while stack:
        node = stack.pop()
        if getattr(node, "type", "") == "ERROR" or getattr(node, "is_missing", False):
            return node
        if getattr(node, "has_error", False):
            children = getattr(node, "children", None) or []
            if not children:
                return node
            if fallback is None:
                fallback = node
            stack.extend(reversed(children))
    return fallback


def validate_ast_syntax(resolved: Path, content: str) -> Optional[str]:
    """Check ``content`` with Tree-sitter for syntax errors when a grammar exists."""
    lang = EXTENSIONS_MAP.get(resolved.suffix.lower())
    if not lang or lang not in LANGUAGE_MODULES:
        return None
    try:
        parser = _get_code_parser()._get_parser(lang)
        tree = parser.parse(content.encode("utf-8", errors="replace"))
    except Exception:
        return None

    root = getattr(tree, "root_node", None)
    if root is None or not getattr(root, "has_error", False):
        return None

    err_node = _find_first_syntax_error(root) or root
    row, col = getattr(err_node, "start_point", (0, 0))
    line_no, col_no = int(row) + 1, int(col) + 1
    lines = content.splitlines()
    snippet = ""
    if 1 <= line_no <= len(lines):
        snippet = lines[line_no - 1].strip()
        if len(snippet) > 96:
            snippet = snippet[:93] + "..."
    return (
        f"UNVERIFIED_EDIT: Syntax error in {resolved.name} at line {line_no}, "
        f"column {col_no} near {snippet!r}. Fix the {lang} syntax and call write_file again."
    )


def _norm_abs_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _is_staged_target(candidate: Path, staged_keys: set[str], match_prefix_dir: bool = False) -> bool:
    c_key = _norm_abs_key(candidate)
    if c_key in staged_keys:
        return True
    if match_prefix_dir:
        prefix = c_key.rstrip(os.sep) + os.sep
        return any(sk.startswith(prefix) for sk in staged_keys)
    return False


def validate_local_relative_imports(
    resolved: Path,
    content: str,
    project_root: Path,
    staged_paths: Iterable[str] = (),
) -> Optional[str]:
    """Verify local relative imports in Python and JS/TS resolve on disk or in staged writes."""
    suffix = resolved.suffix.lower()
    if suffix not in {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs"}:
        return None

    root_res = project_root.resolve()
    staged_keys = {_norm_abs_key(Path(p)) for p in staged_paths if p}

    if suffix == ".py":
        for match in _PY_REL_IMPORT_RE.finditer(content):
            rel_spec = match.group(1).strip()
            dots = len(rel_spec) - len(rel_spec.lstrip("."))
            mod_part = rel_spec[dots:].strip(".")
            if not mod_part:
                continue
            base_dir = resolved.parent
            for _ in range(max(0, dots - 1)):
                base_dir = base_dir.parent
            try:
                if not base_dir.resolve().is_relative_to(root_res):
                    continue
            except ValueError:
                continue

            sub_parts = [p for p in mod_part.split(".") if p]
            target_base = base_dir.joinpath(*sub_parts)
            candidates = [
                target_base.with_suffix(".py"),
                target_base.with_suffix(".pyi"),
                target_base / "__init__.py",
            ]
            exists = any(c.is_file() or _is_staged_target(c, staged_keys) for c in candidates)
            if not exists and (target_base.is_dir() or _is_staged_target(target_base, staged_keys, match_prefix_dir=True)):
                exists = True
            if not exists:
                return (
                    f"UNVERIFIED_EDIT: Unresolved relative import '{rel_spec}' in {resolved.name} "
                    f"(target module not found in repository or staged writes)."
                )
        return None

    for match in _JS_REL_IMPORT_RE.finditer(content):
        spec = match.group(1).strip()
        if Path(spec).suffix.lower() in _NON_CODE_JS_EXTS:
            continue
        raw_target = (resolved.parent / spec).resolve()
        try:
            if not raw_target.is_relative_to(root_res):
                continue
        except ValueError:
            continue

        candidates = [raw_target]
        if not raw_target.suffix:
            candidates.extend(raw_target.with_suffix(ext) for ext in _JS_CODE_EXTS)
            candidates.extend(raw_target / f"index{ext}" for ext in _JS_CODE_EXTS)
        elif raw_target.suffix.lower() in {".js", ".jsx", ".mjs", ".cjs"}:
            candidates.extend(raw_target.with_suffix(ext) for ext in _JS_CODE_EXTS)

        if not any(c.is_file() or _is_staged_target(c, staged_keys) for c in candidates):
            return (
                f"UNVERIFIED_EDIT: Unresolved relative import '{spec}' in {resolved.name} "
                f"(target module not found in repository or staged writes)."
            )
    return None


def external_dependents_for_file(
    graph: Any,
    rel_posix: str,
    project_root: Path,
    max_files: int = 8,
) -> list[dict]:
    """Return sorted downstream dependent files for ``rel_posix`` from ``CodeGraph``."""
    if graph is None or not hasattr(graph, "direct_graph"):
        return []
    affected: dict[str, int] = {}
    root_res = project_root.resolve()
    try:
        for node_id, data in graph.direct_graph.nodes(data=True):
            node_file = data.get("file", "")
            if not node_file:
                continue
            node_posix = Path(node_file).as_posix()
            if not (node_posix == rel_posix or node_posix.endswith(f"/{rel_posix}")):
                continue
            for dep in graph.get_all_downstream_dependents(node_id):
                dep_file = dep.get("file")
                if not dep_file:
                    continue
                try:
                    dep_rel = Path(dep_file).resolve().relative_to(root_res).as_posix()
                except Exception:
                    dep_rel = Path(dep_file).as_posix()
                if dep_rel != rel_posix:
                    affected[dep_rel] = affected.get(dep_rel, 0) + 1
    except Exception:
        return []
    ranked = sorted(affected.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"file": f, "symbols": c} for f, c in ranked[:max_files]]


def compute_file_risk(rel_posix: str, is_new: bool, dependents: list[dict]) -> dict:
    """Compute a deterministic structural blast-radius risk tier for an edit."""
    dep_files = len(dependents)
    dep_symbols = sum(int(d.get("symbols", 0)) for d in dependents)
    lowered = rel_posix.lower()
    sensitive = any(tok in lowered for tok in _SENSITIVE_PATH_TOKENS)

    if is_new and not sensitive:
        level, score = "low", 10
    elif dep_files >= 3 or dep_symbols >= 6 or (sensitive and dep_files >= 1):
        level, score = "high", min(95, 60 + dep_files * 10)
    elif dep_files >= 1 or sensitive:
        level, score = "medium", min(59, 30 + dep_files * 10)
    else:
        level, score = "low", 15

    return {
        "level": level,
        "score": score,
        "dependentFiles": dep_files,
        "dependentSymbols": dep_symbols,
    }


def _norm_rel(path: str | Path, project_root: Path) -> str:
    raw = str(path or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    root_res = project_root.resolve()
    try:
        resolved = p.resolve() if p.is_absolute() else (root_res / p).resolve()
        return resolved.relative_to(root_res).as_posix().lower()
    except Exception:
        return p.as_posix().lstrip("./").lower()


@dataclass
class InspectionLedger:
    """Tracks files read and blast-radius impacts inspected during a session."""

    read_files: set[str] = field(default_factory=set)
    impact_files: set[str] = field(default_factory=set)
    verified_writes: int = 0
    blocked_writes: int = 0

    def record_read(self, file_path: str | Path, project_root: Path) -> None:
        key = _norm_rel(file_path, project_root)
        if key:
            self.read_files.add(key)

    def record_symbol_inspection(self, symbol_id: str, project_root: Path, graph: Any = None) -> None:
        raw_sym = (symbol_id or "").strip()
        if ":" in raw_sym:
            self.impact_files.add(_norm_rel(raw_sym.split(":", 1)[0], project_root))
        if graph is not None and hasattr(graph, "direct_graph"):
            nodes = graph.direct_graph.nodes
            if raw_sym in nodes:
                node_file = nodes[raw_sym].get("file", "")
                if node_file:
                    self.impact_files.add(_norm_rel(node_file, project_root))
            elif raw_sym:
                suffix = f":{raw_sym}"
                for nid, data in nodes(data=True):
                    if nid == raw_sym or nid.endswith(suffix) or str(nid).split(":")[-1] == raw_sym:
                        nf = data.get("file", "")
                        if nf:
                            self.impact_files.add(_norm_rel(nf, project_root))

    def record_tool_observation(
        self,
        tool_name: str,
        tool_args: dict,
        result: str,
        project_root: Path,
        graph: Any = None,
    ) -> None:
        res_str = str(result or "")
        if tool_name == "read_file" and not res_str.startswith(
            ("Blocked:", "File not found", "Error", "Index DB not found")
        ):
            self.record_read(tool_args.get("file_path", ""), project_root)
        elif tool_name in {"analyze_impact", "get_symbol_relations"} and "not found" not in res_str[:80].lower():
            self.record_symbol_inspection(tool_args.get("symbol_id", ""), project_root, graph=graph)

    def check_before_write(self, resolved: Path, project_root: Path, graph: Any = None) -> Optional[str]:
        """Enforce prior read and blast-radius inspection before modifying existing files."""
        if not resolved.exists():
            self.verified_writes += 1
            return None

        root_res = project_root.resolve()
        try:
            rel_posix = resolved.resolve().relative_to(root_res).as_posix()
        except ValueError:
            rel_posix = resolved.name
        key = rel_posix.lower()

        if key not in self.read_files:
            self.blocked_writes += 1
            return (
                f"UNVERIFIED_EDIT: Cannot modify existing file '{rel_posix}' before reading it. "
                f"Call read_file('{rel_posix}') first to verify current code and line numbers."
            )

        deps = external_dependents_for_file(graph, rel_posix, root_res)
        if deps and key not in self.impact_files and not all(d["file"].lower() in self.read_files for d in deps):
            self.blocked_writes += 1
            dep_list = ", ".join(d["file"] for d in deps[:4])
            return (
                f"UNVERIFIED_EDIT: '{rel_posix}' has {len(deps)} downstream dependent file(s) ({dep_list}). "
                f"Call analyze_impact or get_symbol_relations on the modified symbol(s) in '{rel_posix}' "
                f"before calling write_file."
            )

        self.verified_writes += 1
        return None


def active_inspection_ledger() -> Optional[InspectionLedger]:
    """Return the active ContextVar inspection ledger, if any."""
    return _ACTIVE_LEDGER.get()


@contextmanager
def bind_inspection_ledger(ledger: Optional[InspectionLedger]):
    """Bind ``ledger`` as the active ContextVar inspection ledger."""
    token = _ACTIVE_LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _ACTIVE_LEDGER.reset(token)
