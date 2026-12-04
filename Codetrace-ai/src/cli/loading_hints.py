"""Lightweight, zero-dependency 2-line loading indicator with micro-learning tips."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request
from pathlib import Path

HINTS_URL = "https://raw.githubusercontent.com/Viraj465/CodeTrace-ai/main/Codetrace-ai/assets/loading-hints.json"
CACHE_TTL_SECONDS = 7 * 24 * 3600
FETCH_TIMEOUT = 2.0
MAX_HINT_LEN = 100
MAX_FETCH_BYTES = 65536
TIP_REVEAL_DELAY = 1.5
VERB_ROTATE_SECONDS = 5.0

_BUILTIN_VERBS: tuple[str, ...] = (
    "Codetracing",
    "Spelunking",
    "Sleuthing",
    "Untangling",
    "Cogitating",
    "Percolating",
    "Combobulating",
    "Grokking",
    "Excavating",
    "Triangulating",
)

_BUILTIN_TIPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Use grep_codebase for exact names; search_codebase for concepts.", ("codetrace",)),
    ("Chunk KL/softmax over seq length or use bf16 to cut LLM eval VRAM.", ("ai",)),
    ("Index columns you filter or join on; unindexed joins scan whole tables.", ("backend",)),
    ("Cache-aside: read cache, on miss hit the DB, then populate with a TTL.", ("sysdesign",)),
    ("Memoize expensive React children so parent re-renders stay cheap.", ("frontend",)),
    ("Run analyze_impact before renaming a symbol to see every caller.", ("codetrace",)),
    ("Make retried writes idempotent with a client-supplied idempotency key.", ("backend", "sysdesign")),
    ("Stream LLM tokens to the UI; perceived latency beats total latency.", ("ai", "frontend")),
)

_TAG_KEYWORDS: dict[str, frozenset[str]] = {
    "ai": frozenset({
        "llm", "model", "torch", "gpu", "cuda", "oom", "vram", "embedding",
        "train", "lora", "prompt", "agent", "inference", "logits", "tokenizer",
    }),
    "backend": frozenset({
        "api", "endpoint", "route", "sql", "database", "db", "query", "auth",
        "server", "fastapi", "django", "flask", "orm", "migration",
    }),
    "frontend": frozenset({
        "react", "ui", "css", "component", "render", "html", "tsx", "jsx",
        "vue", "dom", "frontend", "layout",
    }),
    "sysdesign": frozenset({
        "architecture", "scale", "scaling", "cache", "queue", "latency",
        "throughput", "microservice", "distributed", "design", "load",
    }),
    "devops": frozenset({
        "docker", "deploy", "ci", "kubernetes", "k8s", "pipeline", "yaml",
    }),
    "security": frozenset({
        "vuln", "injection", "xss", "csrf", "secret", "password",
        "credential", "security",
    }),
}

_EXT_TAGS: dict[str, str] = {
    ".ipynb": "ai",
    ".sql": "backend",
    ".go": "backend",
    ".java": "backend",
    ".rs": "backend",
    ".php": "backend",
    ".cs": "backend",
    ".tsx": "frontend",
    ".jsx": "frontend",
    ".css": "frontend",
    ".scss": "frontend",
    ".html": "frontend",
    ".vue": "frontend",
    ".svelte": "frontend",
    ".yaml": "devops",
    ".yml": "devops",
    ".toml": "devops",
    ".sh": "devops",
}

_HINTS: dict | None = None
_refresh_started = False
_UNSET = object()


def _reset_for_tests() -> None:
    """Reset module-level memoized state for isolated unit tests."""
    global _HINTS, _refresh_started
    _HINTS = None
    _refresh_started = False


def get_cache_dir() -> Path:
    """Return the per-user CodeTrace cache directory for the current OS."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "codetrace"


def is_offline() -> bool:
    """Return True if network calls are disabled via environment flags."""
    return (
        os.environ.get("CODETRACE_OFFLINE") == "1"
        or os.environ.get("HF_HUB_OFFLINE") == "1"
    )


def tips_enabled(config_show_tips: bool = True) -> bool:
    """Return True when micro-learning tips should be displayed."""
    return bool(config_show_tips) and os.environ.get("CODETRACE_NO_TIPS") != "1"


def _builtin_hints() -> dict:
    return {
        "verbs": list(_BUILTIN_VERBS),
        "tips": [{"text": text, "tags": list(tags)} for text, tags in _BUILTIN_TIPS],
    }


def _validate(data: object) -> dict | None:
    """Validate and normalize a hints payload, returning None if malformed."""
    try:
        if not isinstance(data, dict):
            return None

        raw_verbs = data.get("verbs")
        if not isinstance(raw_verbs, list) or not (1 <= len(raw_verbs) <= 200):
            return None
        verbs: list[str] = []
        for item in raw_verbs:
            if not isinstance(item, str):
                return None
            cleaned = item.strip()
            if not cleaned or len(cleaned) > MAX_HINT_LEN:
                return None
            verbs.append(cleaned)

        raw_tips = data.get("tips")
        if not isinstance(raw_tips, list) or not (1 <= len(raw_tips) <= 500):
            return None
        tips: list[dict] = []
        for item in raw_tips:
            if isinstance(item, str):
                cleaned = item.strip()
                if not cleaned or len(cleaned) > MAX_HINT_LEN:
                    return None
                tips.append({"text": cleaned, "tags": []})
            elif isinstance(item, dict):
                raw_text = item.get("text")
                if not isinstance(raw_text, str):
                    return None
                cleaned = raw_text.strip()
                if not cleaned or len(cleaned) > MAX_HINT_LEN:
                    return None
                raw_tags = item.get("tags", [])
                if not isinstance(raw_tags, list):
                    return None
                tags: list[str] = []
                for tag in raw_tags:
                    if not isinstance(tag, str):
                        return None
                    t = tag.strip().lower()
                    if t:
                        tags.append(t)
                tips.append({"text": cleaned, "tags": tags})
            else:
                return None

        return {"verbs": verbs, "tips": tips}
    except Exception:
        return None


def _write_json_atomic(path: Path, data: object) -> None:
    """Atomically write JSON via a PID-scoped temporary file and Path.replace()."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _read_cache(cache_dir: Path) -> tuple[dict | None, float]:
    """Read and validate hints.json from cache_dir, returning (hints, fetched_at)."""
    cache_file = cache_dir / "hints.json"
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        validated = _validate(raw)
        if validated is None:
            return None, 0.0
        fetched_at = raw.get("fetched_at", 0.0)
        if not isinstance(fetched_at, (int, float)) or isinstance(fetched_at, bool):
            fetched_at = 0.0
        return validated, float(fetched_at)
    except Exception:
        return None, 0.0


def _fetch_and_store(cache_dir: Path) -> None:
    """Background daemon fetch of remote hints JSON; swallows all errors."""
    try:
        req = urllib.request.Request(HINTS_URL, headers={"User-Agent": "codetrace-ai"})
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
            raw = resp.read(MAX_FETCH_BYTES + 1)
        if len(raw) > MAX_FETCH_BYTES:
            return
        parsed = json.loads(raw.decode("utf-8"))
        validated = _validate(parsed)
        if validated is None:
            return
        _write_json_atomic(
            cache_dir / "hints.json",
            {"fetched_at": time.time(), **validated},
        )
    except Exception:
        pass


def load_hints(cache_dir: Path | None = None, *, allow_refresh: bool = True) -> dict:
    """Load hints from cache or built-in fallback, refreshing asynchronously if stale."""
    global _HINTS, _refresh_started
    if _HINTS is not None:
        return _HINTS

    target_dir = cache_dir if cache_dir is not None else get_cache_dir()
    cached, fetched_at = _read_cache(target_dir)
    hints = cached if cached is not None else _builtin_hints()
    _HINTS = hints

    if (
        allow_refresh
        and not _refresh_started
        and not is_offline()
        and (time.time() - fetched_at > CACHE_TTL_SECONDS)
        and HINTS_URL.startswith("https://")
    ):
        _refresh_started = True
        thread = threading.Thread(
            target=_fetch_and_store,
            args=(target_dir,),
            daemon=True,
        )
        thread.start()

    return hints


def infer_context_tags(query: str = "", extensions: object = ()) -> set[str]:
    """Infer relevant engineering domain tags from the user query and file extensions."""
    tags: set[str] = set()

    if query:
        normalized = "".join(
            ch if (ch.isalnum() or ch == "_") else " "
            for ch in query.lower()
        )
        words = set(normalized.split())
        for tag, keywords in _TAG_KEYWORDS.items():
            if words & keywords:
                tags.add(tag)

    for ext in extensions or ():
        if not isinstance(ext, str):
            continue
        item = ext.strip().lower()
        if not item:
            continue
        if item == "dockerfile" or Path(item).name.lower() == "dockerfile":
            tags.add("devops")
            continue
        suffix = item if item.startswith(".") else Path(item).suffix.lower()
        mapped = _EXT_TAGS.get(suffix)
        if mapped:
            tags.add(mapped)

    return tags


def pick_tip(
    hints: dict,
    preferred: set[str] | frozenset[str],
    fallback: set[str] | frozenset[str] = frozenset(),
    cache_dir: Path | None = None,
) -> str | None:
    """Pick a tip without repeating on consecutive runs, biasing toward context tags."""
    tips = hints.get("tips") or []
    if not tips:
        return None

    target_dir = cache_dir if cache_dir is not None else get_cache_dir()
    state_path = target_dir / "tip_state.json"
    n = len(tips)
    sig = hashlib.sha1("\n".join(t["text"] for t in tips).encode("utf-8")).hexdigest()[:12]

    order: list[int] | None = None
    pos = 0
    last_idx: int | None = None

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(state, dict):
            s_order = state.get("order")
            s_pos = state.get("pos")
            if (
                isinstance(s_order, list)
                and len(s_order) == n
                and sorted(s_order) == list(range(n))
                and isinstance(s_pos, int)
                and not isinstance(s_pos, bool)
                and 0 <= s_pos <= n
            ):
                if s_pos > 0:
                    last_idx = s_order[s_pos - 1]
                elif s_order:
                    last_idx = s_order[-1]
                if state.get("sig") == sig and s_pos < n:
                    order = list(s_order)
                    pos = s_pos
    except Exception:
        pass

    if order is None:
        order = list(range(n))
        random.shuffle(order)
        if last_idx is not None and n > 1 and order[0] == last_idx:
            order[0], order[-1] = order[-1], order[0]
        pos = 0

    for tag_set in (preferred, fallback):
        if not tag_set:
            continue
        matched = False
        for i in range(pos, n):
            tip_tags = set(tips[order[i]].get("tags") or ())
            if tip_tags & tag_set:
                order[pos], order[i] = order[i], order[pos]
                matched = True
                break
        if matched:
            break

    chosen_idx = order[pos]
    pos += 1
    _write_json_atomic(state_path, {"sig": sig, "order": order, "pos": pos})
    return tips[chosen_idx]["text"]


class LoadingIndicator:
    """Transient 2-line Rich spinner (Line 1: verb + tool, Line 2: delayed tip)."""

    def __init__(
        self,
        console,
        *,
        query: str = "",
        project_exts: object = (),
        show_tips: bool = True,
    ) -> None:
        self._console = console
        self._enabled = bool(
            getattr(console, "is_terminal", False)
            and not getattr(console, "is_dumb_terminal", False)
            and (
                getattr(console, "file", None) is not sys.stdout
                or sys.stdout.isatty()
                or getattr(console, "is_terminal", False)
            )
        )
        self._show_tips = tips_enabled(show_tips)
        self._preferred = infer_context_tags(query=query)
        self._fallback = infer_context_tags(extensions=project_exts)
        self._live = None
        self._spinner = None
        self._tool: str | None = None
        self._detail = ""
        self._tip: object = _UNSET
        self._verbs: list[str] | None = None
        self._verb_offset = 0
        self._started = 0.0

    def start(self, tool: str | None = None, detail: str = "") -> None:
        """Start the indicator or update tool/detail in place without flicker."""
        self._tool = tool
        self._detail = detail or ""
        if not self._enabled:
            return
        if self._live is not None:
            return

        from rich.live import Live
        from rich.spinner import Spinner

        self._verbs = load_hints()["verbs"]
        self._verb_offset = random.randrange(len(self._verbs))
        self._started = time.monotonic()
        self._spinner = Spinner("dots")
        self._live = Live(
            console=self._console,
            get_renderable=self._render,
            refresh_per_second=8,
            transient=True,
        )
        self._live.start()

    def stop(self) -> None:
        """Stop the transient Live display if active (idempotent)."""
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
            finally:
                self._live = None

    def _render(self):
        from rich.console import Group
        from rich.spinner import Spinner
        from rich.text import Text

        if not self._verbs:
            self._verbs = load_hints()["verbs"]
        if self._spinner is None:
            self._spinner = Spinner("dots")

        elapsed = max(0.0, time.monotonic() - self._started)
        verb = self._verbs[
            (self._verb_offset + int(elapsed // VERB_ROTATE_SECONDS)) % len(self._verbs)
        ]

        line1 = Text(no_wrap=True, overflow="ellipsis")
        line1.append(f"{verb}...", style="bold dark_orange")
        if self._tool:
            line1.append(f" ({self._tool})", style="cyan")
        if self._detail:
            detail = " ".join(self._detail.split())
            if len(detail) > 80:
                detail = detail[:79] + "…"
            line1.append(f" · {detail}", style="dim")

        self._spinner.update(text=line1)

        if self._show_tips and elapsed > TIP_REVEAL_DELAY:
            if self._tip is _UNSET:
                self._tip = pick_tip(load_hints(), self._preferred, self._fallback)
            if self._tip:
                tip_line = Text(
                    f"  Tip: {self._tip}",
                    style="dim",
                    no_wrap=True,
                    overflow="ellipsis",
                )
                return Group(self._spinner, tip_line)

        return self._spinner

    def __enter__(self) -> "LoadingIndicator":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
