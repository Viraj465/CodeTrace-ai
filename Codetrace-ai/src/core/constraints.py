"""
Constraint manifest enforcement for governed edits (.codetrace/constraints.yaml).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pathspec
import yaml

from ..constants import CODETRACE_DIR_NAME, CONSTRAINTS_FILENAMES

_PY_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+([A-Za-z0-9_.]+)", re.MULTILINE)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from\s+|require\s*\(\s*)['"]([^'"]+)['"]""",
    re.MULTILINE,
)


def _match_globs(rel_posix: str, patterns: list[str]) -> bool:
    if not patterns:
        return False
    spec = pathspec.PathSpec.from_lines("gitignore", [str(p) for p in patterns if p])
    return spec.match_file(rel_posix)


def _extract_imports(content: str) -> list[str]:
    targets: list[str] = []
    targets.extend(m.group(1) for m in _PY_IMPORT_RE.finditer(content))
    targets.extend(m.group(1) for m in _JS_IMPORT_RE.finditer(content))
    return targets


def check_write_constraints(
    resolved_path: Path,
    content: str,
    project_root: Path,
) -> Optional[str]:
    """
    Validate a proposed/direct write against ``.codetrace/constraints.yaml``
    (or ``.yml``) if present.

    Returns ``None`` when allowed or no manifest exists, or a ``Blocked by
    constraint ...`` reason string on violation (failing closed on malformed YAML).
    """
    codetrace_dir = project_root / CODETRACE_DIR_NAME
    manifest_path = None
    for candidate_name in CONSTRAINTS_FILENAMES:
        candidate = codetrace_dir / candidate_name
        if candidate.is_file():
            manifest_path = candidate
            break
    if manifest_path is None:
        return None

    try:
        raw = manifest_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) or {}
    except Exception as exc:
        return f"Blocked by constraint: invalid {manifest_path.name} ({exc})"

    if not isinstance(data, dict):
        return f"Blocked by constraint: {manifest_path.name} must define a YAML mapping"

    try:
        rel_posix = resolved_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        rel_posix = resolved_path.name

    # 1. Read-only zones
    read_only = data.get("read_only") or []
    if isinstance(read_only, list) and _match_globs(rel_posix, read_only):
        return (
            f"Blocked by constraint ({manifest_path.name}): "
            f"'{rel_posix}' is in a read-only zone"
        )

    # 2. Forbidden regex patterns
    forbidden_patterns = data.get("forbidden_patterns") or []
    if isinstance(forbidden_patterns, list):
        for entry in forbidden_patterns:
            if isinstance(entry, str):
                pattern, msg, paths = entry, f"forbidden pattern {entry!r}", None
            elif isinstance(entry, dict):
                pattern = str(entry.get("pattern") or "")
                msg = str(entry.get("message") or f"forbidden pattern {pattern!r}")
                paths = entry.get("paths")
            else:
                continue
            if not pattern:
                continue
            if isinstance(paths, list) and paths and not _match_globs(rel_posix, paths):
                continue
            try:
                if re.search(pattern, content):
                    return f"Blocked by constraint ({manifest_path.name}): {msg}"
            except re.error as exc:
                return f"Blocked by constraint ({manifest_path.name}): invalid regex {pattern!r} ({exc})"

    # 3. Layer import rules
    layer_rules = data.get("layer_rules") or []
    if isinstance(layer_rules, list):
        imports = _extract_imports(content)
        for rule in layer_rules:
            if not isinstance(rule, dict):
                continue
            from_globs = rule.get("from")
            if isinstance(from_globs, str):
                from_globs = [from_globs]
            if not isinstance(from_globs, list) or not _match_globs(rel_posix, from_globs):
                continue
            forbid = [str(x).strip() for x in (rule.get("forbid_imports") or []) if x]
            msg = str(rule.get("message") or "").strip()
            for imp in imports:
                for bad in forbid:
                    if (
                        imp == bad
                        or imp.startswith(f"{bad}.")
                        or imp.startswith(f"{bad}/")
                        or f"/{bad}" in imp
                    ):
                        detail = msg or f"'{rel_posix}' may not import '{imp}'"
                        return f"Blocked by constraint ({manifest_path.name}): layer rule violation ({detail})"

    return None
