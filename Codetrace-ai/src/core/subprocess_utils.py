"""Safe subprocess binary resolution and environment hardening helpers."""

from __future__ import annotations

import os
import sys


def safe_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of os.environ hardened against Windows CWD binary/DLL hijacking."""
    env = os.environ.copy()
    if sys.platform == "win32":
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    if extra:
        env.update(extra)
    return env


def resolve_system_binary(name: str) -> str | None:
    """
    Resolve a system executable from absolute, non-CWD PATH directories only.

    Unlike stdlib ``shutil.which()`` on Windows, this never prepends ``.``
    (os.curdir) and skips empty, relative, or CWD entries in PATH so an
    untrusted repository in the current working directory cannot hijack
    system commands such as ``git`` or ``nvidia-smi``.
    """
    if not name or os.path.dirname(name):
        return None

    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return None

    try:
        cwd_norm = os.path.normcase(os.path.abspath(os.getcwd()))
    except OSError:
        cwd_norm = ""

    search_dirs: list[str] = []
    for entry in raw_path.split(os.pathsep):
        cleaned = entry.strip().strip('"')
        if not cleaned or cleaned in {".", "./", ".\\"}:
            continue
        if not os.path.isabs(cleaned):
            continue
        norm_dir = os.path.normcase(os.path.abspath(cleaned))
        if cwd_norm and norm_dir == cwd_norm:
            continue
        search_dirs.append(cleaned)

    if not search_dirs:
        return None

    if sys.platform == "win32":
        pathext_raw = os.getenv("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
        pathext = [ext for ext in pathext_raw.split(os.pathsep) if ext]
        if any(name.lower().endswith(ext.lower()) for ext in pathext):
            candidates = [name]
        else:
            candidates = [name + ext for ext in pathext]
    else:
        candidates = [name]

    for directory in search_dirs:
        for candidate in candidates:
            full_path = os.path.join(directory, candidate)
            if os.path.isfile(full_path) and os.access(full_path, os.F_OK | os.X_OK):
                return full_path
    return None
