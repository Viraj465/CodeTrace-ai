"""Prompt building, tool-schema sanitization, index preflight, and output governance."""

from __future__ import annotations

import copy
import logging
import re
from pathlib import Path
from typing import Any, Optional

from ...config import get_project_db_dir
from ...constants import PREFLIGHT_MAX_PATHS, STRICT_SCHEMA_PROVIDERS as _STRICT_SCHEMA_PROVIDERS
from .prompts import OLLAMA_SYSTEM_PROMPT, SYSTEM_PROMPT
from .tools import inspect_index_impl

logger = logging.getLogger(__name__)


class _ContextBuilderMixin:
    """Message assembly, automatic index preflight, schema sanitization, and governance checks."""

    _PREFLIGHT_MAX_PATHS = PREFLIGHT_MAX_PATHS

    def _sanitize_tools_for_provider(self, tools: list[dict]) -> list[dict]:
        """Strip JSON-schema keys rejected by non-OpenAI OpenAI-compatible endpoints."""
        if self.provider in _STRICT_SCHEMA_PROVIDERS:
            return tools

        def _clean_schema(schema: dict) -> dict:
            schema = dict(schema)
            schema.pop("additionalProperties", None)
            schema.pop("$schema", None)

            if "properties" in schema and isinstance(schema["properties"], dict):
                schema["properties"] = {
                    k: _clean_schema(v) if isinstance(v, dict) else v
                    for k, v in schema["properties"].items()
                }
            if "items" in schema and isinstance(schema["items"], dict):
                schema["items"] = _clean_schema(schema["items"])
            for union_key in ("anyOf", "oneOf", "allOf"):
                if union_key in schema and isinstance(schema[union_key], list):
                    schema[union_key] = [
                        _clean_schema(s) if isinstance(s, dict) else s
                        for s in schema[union_key]
                    ]
            return schema

        sanitized = []
        for tool in copy.deepcopy(tools):
            tool.pop("strict", None)
            if "function" in tool and isinstance(tool["function"], dict):
                fn = tool["function"]
                fn.pop("strict", None)
                if "parameters" in fn and isinstance(fn["parameters"], dict):
                    fn["parameters"] = _clean_schema(fn["parameters"])
            sanitized.append(tool)
        return sanitized

    _QUERY_STOPWORDS = frozenset({
        "a", "about", "all", "an", "analyze", "and", "any", "are", "architecture",
        "as", "at", "be", "broken", "bug", "bugs", "by", "can", "check", "class",
        "classes", "code", "codebase", "could", "describe", "detail", "details",
        "dir", "directory", "do", "does", "error", "errors", "every", "explain",
        "file", "files", "find", "fix", "folder", "folders", "for", "from",
        "function", "functions", "give", "has", "have", "help", "how", "i", "in",
        "index", "indexed", "inside", "into", "is", "issue", "issues", "it", "its",
        "list", "look", "make", "me", "method", "methods", "module", "modules",
        "my", "of", "on", "or", "overview", "package", "path", "please", "project",
        "repo", "repository", "review", "search", "see", "show", "so", "some",
        "subsystem", "summary", "system", "tell", "that", "the", "their", "them",
        "there", "these", "this", "to", "trace", "understand", "up", "us", "use",
        "used", "uses", "using", "walk", "what", "where", "which", "why", "with",
        "work", "working", "works", "you", "your",
    })

    def _extract_index_queries(self, query: str) -> list[str]:
        """Derive a deduplicated set of path/folder/keyword queries for automatic index preflight."""
        lowered = query.lower()
        candidates = [""]

        path_hints = {"src", "lib", "app", "apps", "routes", "router", "components"}
        for hint in path_hints:
            if re.search(rf"\b{re.escape(hint)}\b", lowered):
                candidates.append(hint)

        # Explicit folder/module/package patterns: "interp folder", "folder interp", "in hackrl"
        folder_patterns = (
            r"\b([A-Za-z0-9_-]{2,})\s+(?:folder|directory|dir|module|package|subsystem)\b",
            r"\b(?:folder|directory|dir|module|package|subsystem)\s+([A-Za-z0-9_./\\-]{2,})\b",
        )
        for pat in folder_patterns:
            for match in re.finditer(pat, query, flags=re.IGNORECASE):
                tok = match.group(1).strip().strip("'\"")
                if tok and tok.lower() not in self._QUERY_STOPWORDS:
                    candidates.append(tok)

        raw_tokens = re.findall(r"[A-Za-z0-9_./\\\\-]+", query)
        for token in raw_tokens:
            t = token.strip().strip("'\"").rstrip(".,:;!?")
            if not t:
                continue
            tl = t.lower()
            if "/" in t or "\\" in t:
                candidates.append(t)
            elif "." in t and not t.startswith("."):
                candidates.append(t)
            elif tl in path_hints:
                candidates.append(tl)
            elif len(t) >= 3 and tl not in self._QUERY_STOPWORDS and not t.isdigit():
                candidates.append(t)

        seen: set[str] = set()
        ordered: list[str] = []
        for c in candidates:
            key = c.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(c)
        return ordered[:6]

    @staticmethod
    def _relativize_preflight_path(raw_path: str, root: Path) -> str:
        """Normalize an indexed snapshot path to a compact repo-relative POSIX path."""
        try:
            p = Path(raw_path)
            if p.is_absolute():
                return p.resolve().relative_to(root).as_posix()
            return p.as_posix().lstrip("./") or p.as_posix()
        except Exception:
            return Path(raw_path).as_posix()

    def _build_auto_index_context(self, query: str) -> str:
        """Merge derived index-inspection results into a single cached preflight block."""
        is_ollama = bool(getattr(self, "_is_ollama", False))
        max_paths = min(24, self._PREFLIGHT_MAX_PATHS) if is_ollama else self._PREFLIGHT_MAX_PATHS
        queries = self._extract_index_queries(query)
        cache_key = (*queries, f"cap:{max_paths}")
        cache_store = getattr(self, "_auto_index_cache", None)
        if cache_store is None:
            cache_store = {}
            self._auto_index_cache = cache_store
        cached = cache_store.get(cache_key)
        if cached is not None:
            return cached

        header_lines: list[str] = []
        raw_paths: list[str] = []
        root = Path.cwd().resolve()

        for i, q in enumerate(queries):
            result = inspect_index_impl(query=q, limit=max_paths)
            for line in result.splitlines():
                if line.startswith("- "):
                    path = line[2:].strip()
                    if path:
                        raw_paths.append(path)
                elif i == 0 and line.startswith("Project root:"):
                    root_val = line.split(":", 1)[1].strip()
                    if root_val and root_val != "unknown":
                        try:
                            root = Path(root_val).resolve()
                        except Exception:
                            pass
                elif i == 0 and line.startswith(
                    ("Supported files indexed:", "Tracked text snapshots:")
                ):
                    header_lines.append(line)

        paths: list[str] = []
        seen: set[str] = set()
        for raw_p in raw_paths:
            rel_p = self._relativize_preflight_path(raw_p, root)
            if rel_p and rel_p not in seen:
                seen.add(rel_p)
                paths.append(rel_p)

        if not paths:
            context = inspect_index_impl(query="", limit=max_paths)
        else:
            shown = paths[:max_paths]
            lines = ["Index preflight (repo-relative paths) — call inspect_index for more:"]
            lines.extend(header_lines)
            lines.extend(f"- {p}" for p in shown)
            if len(paths) > len(shown):
                lines.append(
                    f"... and {len(paths) - len(shown)} more file(s) — "
                    "use inspect_index with a path filter to see them"
                )
            context = "\n".join(lines)

        cache_store[cache_key] = context
        return context

    def _build_messages(self, query: str, chat_history: list | None = None) -> list[dict]:
        """Assemble system prompts, preflight, chat history, and current user query."""
        messages: list[dict] = []

        base_prompt = OLLAMA_SYSTEM_PROMPT if self._is_ollama else SYSTEM_PROMPT
        stable_system = (
            f"{base_prompt}\n\n"
            "DB-only enforcement: Use only indexed DB evidence. "
            "Do not assume filesystem access. "
            "If evidence is missing, explicitly ask for re-index."
        )
        auto_index_context = self._build_auto_index_context(query)

        messages.append({"role": "system", "content": stable_system})
        messages.append({
            "role": "system",
            "content": f"Automatic index preflight:\n{auto_index_context}",
        })

        if chat_history:
            for role, content in chat_history:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": query})
        return messages

    def _preflight_budget(self, messages: list[dict]) -> tuple[list[dict], str | None]:
        """Trim the volatile preflight block if initial messages exceed ``soft_budget``."""
        from .token_manager import count_messages_tokens

        tokens = count_messages_tokens(messages, self.budget._count_model)
        headroom = self.budget.tier.soft_budget - tokens
        if headroom >= 0:
            return messages, None

        fix_cmd = (
            "codetrace set-ctx <N>"
            if getattr(self, "_is_ollama", False)
            else "codetrace set-model-limits --context-window <N>"
        )
        if (
            len(messages) > 1
            and messages[1].get("role") == "system"
            and isinstance(messages[1].get("content"), str)
            and messages[1]["content"].startswith("Automatic index preflight")
        ):
            preflight_content = messages[1]["content"]
            cut_chars = (-headroom + 64) * 4
            keep = max(200, len(preflight_content) - cut_chars)
            if keep < len(preflight_content):
                trimmed = list(messages)
                trimmed[1] = dict(messages[1])
                trimmed[1]["content"] = (
                    preflight_content[:keep]
                    + "\n... [preflight truncated to fit context budget]"
                )
                tokens_after = count_messages_tokens(trimmed, self.budget._count_model)
                logger.warning(
                    "Initial prompt (%d tokens) exceeded soft budget (%d); "
                    "trimmed auto-index preflight to %d tokens.",
                    tokens, self.budget.tier.soft_budget, tokens_after,
                )
                remaining_after = self.budget.tier.context_window - tokens_after
                if remaining_after < self.budget.tier.max_output_tokens:
                    warn = (
                        f"⚠  Context window is tight ({tokens_after:,} / "
                        f"{self.budget.tier.context_window:,} tokens used before "
                        f"the first tool call). Responses may be cut short. "
                        f"Run '{fix_cmd}' to raise the window."
                    )
                    return trimmed, warn
                return trimmed, None

        warn = (
            f"⚠  Initial prompt ({tokens:,} tokens) already fills "
            f"{self.budget.tier.context_window:,}-token window. "
            f"Responses may be cut short or empty. "
            f"Run '{fix_cmd}' to raise the window."
        )
        return messages, warn

    @staticmethod
    def _evidence_notice(report: Optional[dict]) -> Optional[str]:
        """Build a concise warning notice when governance checks detect unverified citations/labels."""
        if not report:
            return None
        label_issues = report.get("evidence_label_issues") or []
        citation_issues = report.get("citation_issues") or []
        if not label_issues and not citation_issues:
            return None
        parts = []
        if label_issues:
            parts.append(f"{len(label_issues)} label evidence gap(s)")
        if citation_issues:
            preview = "; ".join(citation_issues[:2])
            extra = f" (+{len(citation_issues) - 2} more)" if len(citation_issues) > 2 else ""
            parts.append(f"{len(citation_issues)} unverified citation(s): {preview}{extra}")
        return "Evidence check: " + "; ".join(parts)

    def _evaluate_governance(self, text: str) -> tuple[Optional[dict], Optional[str]]:
        """Run non-blocking Governed Pipeline checks on the normalized response."""
        if not text or not text.strip() or self.output_normalizer is None:
            return None, None
        try:
            lookup = None
            db_dir = get_project_db_dir(Path.cwd())
            if db_dir.exists():
                from ..database.sync_manager import SyncManager

                sync = SyncManager(db_dir=str(db_dir))
                cache: dict[str, Any] = {}

                def _lookup(fp: str):
                    if fp not in cache:
                        cache[fp] = sync.get_file_snapshot(fp)
                    return cache[fp]

                lookup = _lookup

            report = self.output_normalizer.get_quality_report(
                text, snapshot_lookup=lookup
            )
            notice = self._evidence_notice(report)
            if notice:
                logger.debug("Governed pipeline notice: %s", notice)
            return report, notice
        except Exception as exc:
            logger.debug("Governance check skipped: %s", exc)
            return None, None
