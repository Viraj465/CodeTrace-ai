"""Manifest crawler and background launcher for local Ollama installations.

Locates Ollama's ``manifests/`` directory across environment variables, Ollama
Desktop's SQLite settings (``db.sqlite``), the default ``~/.ollama/models`` path,
and a bounded shallow crawl of local drives, then boots ``ollama serve`` with
``OLLAMA_MODELS`` pointed at the discovered store.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import string
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..constants import LOOPBACK_HOSTS
from .subprocess_utils import resolve_system_binary, safe_subprocess_env

logger = logging.getLogger(__name__)

_BOOT_LOCK = threading.Lock()

UNABLE_TO_LOCATE_MANIFEST_MSG = (
    "Unable to locate Ollama's manifest files — please boot the Ollama server "
    "in the background and Codetrace will auto-detect and find all models present."
)

_CRAWL_SKIP_DIRS: frozenset[str] = frozenset({
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "appdata",
    "$recycle.bin",
    "system volume information",
    "recovery",
    "perflogs",
    "msocache",
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".cache",
    ".npm",
    ".cargo",
    ".rustup",
    "library",
    "applications",
    "system",
    "proc",
    "sys",
    "dev",
    "run",
    "snap",
})


def normalize_ollama_root(base_url: str = "http://localhost:11434") -> str | None:
    """Strip ``/v1`` and trailing slashes from an Ollama endpoint URL."""
    root = (base_url or "http://localhost:11434").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    parsed = urlsplit(root)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        return None
    return root


def is_local_ollama_url(base_url: str = "http://localhost:11434") -> bool:
    """Return True if *base_url* points to a loopback address."""
    root = normalize_ollama_root(base_url)
    if not root:
        return False
    host = (urlsplit(root).hostname or "").lower()
    return host in LOOPBACK_HOSTS


def _is_valid_manifest_file(path: Path) -> bool:
    """Return True if *path* is an Ollama JSON manifest file containing layers/schemaVersion."""
    try:
        if not path.is_file() or path.name.startswith("."):
            return False
        size = path.stat().st_size
        if size <= 2 or size > 512_000:
            return False
        raw = path.read_text(encoding="utf-8", errors="ignore").lstrip()
        if not raw.startswith("{"):
            return False
        data = json.loads(raw)
        return isinstance(data, dict) and ("layers" in data or "schemaVersion" in data)
    except Exception:
        return False


def _extract_models_root(candidate: Path) -> Path | None:
    """Return the Ollama models root directory if *candidate* contains valid manifest files."""
    try:
        if not candidate.exists():
            return None
        manifests_dir = candidate if candidate.name.lower() == "manifests" else candidate / "manifests"
        if not manifests_dir.is_dir():
            return None
        for entry in manifests_dir.rglob("*"):
            if _is_valid_manifest_file(entry):
                return manifests_dir.parent.resolve()
    except OSError:
        return None
    return None


def _read_ollama_desktop_models_dir() -> Path | None:
    """Read custom ``models`` directory from Ollama Desktop's SQLite ``settings`` table."""
    db_candidates: list[Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            db_candidates.append(Path(local_app) / "Ollama" / "db.sqlite")
    elif sys.platform == "darwin":
        db_candidates.append(
            Path.home() / "Library" / "Application Support" / "Ollama" / "db.sqlite"
        )
    else:
        db_candidates.append(Path.home() / ".config" / "Ollama" / "db.sqlite")

    for db_path in db_candidates:
        if not db_path.is_file():
            continue
        try:
            con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.0)
            try:
                row = con.execute(
                    "SELECT models FROM settings WHERE models IS NOT NULL AND models != '' LIMIT 1"
                ).fetchone()
                if row and isinstance(row[0], str) and row[0].strip():
                    found = _extract_models_root(Path(row[0].strip()))
                    if found is not None:
                        return found
            finally:
                con.close()
        except Exception:
            continue
    return None


def _candidate_crawl_roots() -> list[Path]:
    """Return drive and home roots for shallow manifest crawling."""
    roots: list[Path] = []
    home = Path.home()
    if home.is_dir():
        roots.append(home)

    if sys.platform == "win32":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.is_dir():
                roots.append(drive)
    else:
        for posix_dir in ("/opt", "/srv", "/var/lib/ollama", "/usr/share/ollama"):
            p = Path(posix_dir)
            if p.is_dir():
                roots.append(p)
    return roots


def _crawl_for_manifests(max_depth: int = 3) -> Path | None:
    """Shallow-crawl local drives/roots up to *max_depth* to locate an Ollama ``manifests/`` store."""
    visited: set[str] = set()

    def _scan_dir(directory: Path, depth: int) -> Path | None:
        try:
            norm = os.path.normcase(str(directory.resolve()))
        except OSError:
            return None
        if norm in visited:
            return None
        visited.add(norm)

        direct = _extract_models_root(directory)
        if direct is not None:
            return direct

        if depth >= max_depth:
            return None

        try:
            with os.scandir(directory) as it:
                subdirs: list[Path] = []
                for entry in it:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    name_lower = entry.name.lower()
                    if name_lower in _CRAWL_SKIP_DIRS:
                        continue
                    if name_lower.startswith(".") and name_lower != ".ollama":
                        continue
                    child_path = Path(entry.path)
                    if name_lower == "manifests" or "ollama" in name_lower:
                        hit = _extract_models_root(child_path)
                        if hit is not None:
                            return hit
                        subdirs.insert(0, child_path)
                    else:
                        subdirs.append(child_path)
        except OSError:
            return None

        for sub in subdirs:
            found = _scan_dir(sub, depth + 1)
            if found is not None:
                return found
        return None

    for root in _candidate_crawl_roots():
        found = _scan_dir(root, 0)
        if found is not None:
            return found
    return None


def locate_ollama_models_root() -> Path | None:
    """Locate the active Ollama models root directory containing ``manifests/``."""
    env_models = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_models:
        found = _extract_models_root(Path(env_models))
        if found is not None:
            return found

    desktop_dir = _read_ollama_desktop_models_dir()
    if desktop_dir is not None:
        return desktop_dir

    default_dir = _extract_models_root(Path.home() / ".ollama" / "models")
    if default_dir is not None:
        return default_dir

    return _crawl_for_manifests(max_depth=3)


def parse_models_from_manifests(models_root: Path | None = None) -> list[str]:
    """Parse installed Ollama model tags directly from ``<models_root>/manifests``."""
    root = models_root or locate_ollama_models_root()
    if root is None:
        return []
    manifests_dir = root if root.name.lower() == "manifests" else root / "manifests"
    if not manifests_dir.is_dir():
        return []

    discovered: set[str] = set()
    try:
        for entry in manifests_dir.rglob("*"):
            if not _is_valid_manifest_file(entry):
                continue
            rel_parts = entry.relative_to(manifests_dir).parts
            if len(rel_parts) == 4:
                registry, namespace, model, tag = rel_parts
                if registry == "registry.ollama.ai" and namespace == "library":
                    discovered.add(f"{model}:{tag}")
                elif registry == "registry.ollama.ai":
                    discovered.add(f"{namespace}/{model}:{tag}")
                else:
                    discovered.add(f"{registry}/{namespace}/{model}:{tag}")
            elif len(rel_parts) == 3:
                namespace, model, tag = rel_parts
                if namespace == "library":
                    discovered.add(f"{model}:{tag}")
                else:
                    discovered.add(f"{namespace}/{model}:{tag}")
    except OSError:
        return []

    return sorted(discovered)


def resolve_ollama_binary() -> str | None:
    """Find the ``ollama`` CLI executable from PATH or standard OS install locations."""
    found = resolve_system_binary("ollama")
    if found:
        return found

    candidates: list[str] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", "")
        if local_app:
            candidates.append(os.path.join(local_app, "Programs", "Ollama", "ollama.exe"))
        if prog_files:
            candidates.append(os.path.join(prog_files, "Ollama", "ollama.exe"))
    elif sys.platform == "darwin":
        candidates.extend([
            "/opt/homebrew/bin/ollama",
            "/usr/local/bin/ollama",
            "/Applications/Ollama.app/Contents/Resources/ollama",
        ])
    else:
        candidates.extend(["/usr/local/bin/ollama", "/usr/bin/ollama"])

    for path in candidates:
        if os.path.isabs(path) and os.path.isfile(path) and os.access(path, os.F_OK | os.X_OK):
            return path
    return None


def fetch_running_ollama_tags(base_url: str = "http://localhost:11434", timeout: float = 2.5) -> list[str] | None:
    """Return the model list from a running Ollama server, or ``None`` if unreachable."""
    root = normalize_ollama_root(base_url)
    if not root:
        return None
    try:
        resp = httpx.get(f"{root}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return [
            m.get("name", "")
            for m in resp.json().get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
    except Exception:
        return None


def boot_local_ollama_with_manifests(
    base_url: str = "http://localhost:11434",
    models_root: Path | None = None,
    timeout_s: float = 8.0,
) -> tuple[bool, Path | None]:
    """Locate Ollama's manifest root and boot ``ollama serve`` with ``OLLAMA_MODELS`` set."""
    root = normalize_ollama_root(base_url)
    if not root or not is_local_ollama_url(root):
        return False, None

    live_tags = fetch_running_ollama_tags(root, timeout=1.5)
    if live_tags:
        return True, models_root

    discovered_root = models_root or locate_ollama_models_root()
    if discovered_root is None:
        return live_tags is not None, None

    os.environ.setdefault("OLLAMA_MODELS", str(discovered_root))

    if live_tags is not None:
        return True, discovered_root

    with _BOOT_LOCK:
        if fetch_running_ollama_tags(root, timeout=1.0) is not None:
            return True, discovered_root

        ollama_bin = resolve_ollama_binary()
        if not ollama_bin:
            return False, discovered_root

        extra_env: dict[str, str] = {"OLLAMA_MODELS": str(discovered_root)}
        parsed = urlsplit(root)
        if parsed.port and parsed.port != 11434 and "OLLAMA_HOST" not in os.environ:
            extra_env["OLLAMA_HOST"] = f"{parsed.hostname}:{parsed.port}"

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": safe_subprocess_env(extra_env),
            "close_fds": True,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            logger.info(
                "Booting 'ollama serve' with OLLAMA_MODELS=%s via %s",
                discovered_root,
                ollama_bin,
            )
            subprocess.Popen([ollama_bin, "serve"], **popen_kwargs)
        except Exception as exc:
            logger.warning("Failed to boot 'ollama serve': %s", exc)
            return False, discovered_root

        deadline = time.monotonic() + max(0.5, timeout_s)
        while time.monotonic() < deadline:
            if fetch_running_ollama_tags(root, timeout=1.0) is not None:
                return True, discovered_root
            time.sleep(0.25)

    return fetch_running_ollama_tags(root, timeout=1.0) is not None, discovered_root


async def boot_local_ollama_with_manifests_async(
    base_url: str = "http://localhost:11434",
    models_root: Path | None = None,
    timeout_s: float = 8.0,
) -> tuple[bool, Path | None]:
    """Async wrapper around :func:`boot_local_ollama_with_manifests`."""
    return await asyncio.to_thread(
        boot_local_ollama_with_manifests, base_url, models_root, timeout_s
    )
