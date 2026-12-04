"""Shared provider helpers, constants re-exports, and HTTP client/error primitives."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Dict
from urllib.parse import urlsplit

import httpx

from ....config import get_user_config_path, load_user_config, save_user_config

from ....constants import (
    CLOUD_READ_TIMEOUT_SECONDS,
    CONNECT_TIMEOUT_SECONDS,
    DEFAULT_TEMPERATURE as _DEFAULT_TEMPERATURE,
    EXC_HINTS as _EXC_HINTS,
    KEYLESS_PROVIDERS as _KEYLESS_PROVIDERS,
    OLLAMA_READ_TIMEOUT_SECONDS,
    OPENROUTER_REFERER,
    OPENROUTER_TITLE,
    PROVIDER_REGISTRY,
    PROVIDER_TEMPERATURE as _PROVIDER_TEMPERATURE,
    STRICT_SCHEMA_PROVIDERS as _STRICT_SCHEMA_PROVIDERS,
    SUPPORTED_API_STYLES,
    TOOL_THOUGHT_TEMPLATES,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PROVIDER_REGISTRY",
    "SUPPORTED_API_STYLES",
    "TOOL_THOUGHT_TEMPLATES",
    "_DEFAULT_TEMPERATURE",
    "_EXC_HINTS",
    "_KEYLESS_PROVIDERS",
    "_PROVIDER_TEMPERATURE",
    "_ProviderCommonMixin",
    "_STRICT_SCHEMA_PROVIDERS",
    "_humanize_tool_call",
    "_is_response_incomplete",
    "_normalize_text_content",
    "describe_exception",
]


def describe_exception(exc: BaseException) -> str:
    """
    Render an exception as a non-empty, user-facing sentence.

    Several httpx timeout classes stringify to an empty string, so always fall
    back to the class name plus a human-readable hint when available.
    """
    name = type(exc).__name__
    detail = str(exc).strip()
    hint = _EXC_HINTS.get(name)

    if detail and hint:
        return f"{hint} ({name}: {detail})"
    if detail:
        return f"{name}: {detail}"
    if hint:
        return f"{hint} ({name})"
    return f"{name} (no further detail)"


def _humanize_tool_call(tool_name: str, tool_input: dict) -> str:
    """Convert a raw tool call into a human-readable thought chain message."""
    template = TOOL_THOUGHT_TEMPLATES.get(tool_name)
    if template:
        try:
            return template.format(**tool_input)
        except KeyError:
            pass
    return f"Using {tool_name}..."


def _normalize_text_content(content: Any) -> str:
    """
    Flatten provider response content (str, list of parts, dict, or content
    object) into plain text.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (int, float, bool)):
        return str(content)
    if isinstance(content, (list, tuple)):
        return "".join(_normalize_text_content(part) for part in content)
    if isinstance(content, dict):
        for key in ("text", "content", "output_text", "value"):
            if key in content:
                return _normalize_text_content(content.get(key))
        if "parts" in content:
            return _normalize_text_content(content.get("parts"))
        return str(content)

    text_attr = getattr(content, "text", None)
    if text_attr is not None:
        return _normalize_text_content(text_attr)

    content_attr = getattr(content, "content", None)
    if content_attr is not None and content_attr is not content:
        return _normalize_text_content(content_attr)

    return str(content)


_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*)?\|?\s*$")
_ABNORMAL_FINISH_REASONS = frozenset({
    "length",
    "max_tokens",
    "malformed_function_call",
    "unexpected_tool_call",
})
_DANGLING_WORD_ENDINGS = (
    " and", " or", " via", " in", " to", " of", " with",
    " from", " for", " by", " as", " the", " a", " an",
)


def _has_degenerate_repetition(text: str) -> bool:
    """Return True if the tail of ``text`` is stuck in a token/regex repetition loop."""
    tail = text[-600:] if len(text) > 600 else text
    if len(tail) < 160:
        return False
    for size in (20, 32, 48):
        if len(tail) >= size * 5:
            probe = tail[-size:]
            if tail.count(probe) >= 5:
                return True
    return False


def _looks_like_truncated_inline_tool_json(text: str) -> bool:
    """Return True if ``text`` cut off inside a raw pseudo-tool-call JSON dump."""
    tail = text[-1200:] if len(text) > 1200 else text
    return (
        "<tool_call>" in tail and "</tool_call>" not in tail
    ) or (
        '"name"' in tail
        and ('"arguments"' in tail or '"parameters"' in tail)
        and (
            "grep_codebase" in tail
            or "search_codebase" in tail
            or "read_file" in tail
            or "inspect_index" in tail
            or "get_symbol_relations" in tail
            or "analyze_impact" in tail
        )
    )


def _is_response_incomplete(text: str, finish_reason: str = "") -> bool:
    """
    Detect whether a model response cut off mid-stream (token limit, Gemini
    ``MALFORMED_FUNCTION_CALL``, unclosed code fence, incomplete Markdown table
    row, bare trailing heading, or dangling mid-sentence connector).
    """
    stripped = (text or "").rstrip()
    if stripped and (
        _has_degenerate_repetition(stripped)
        or _looks_like_truncated_inline_tool_json(stripped)
    ):
        return False

    reason = (finish_reason or "").strip().lower()
    if reason in _ABNORMAL_FINISH_REASONS:
        return True

    if not stripped:
        return False

    fence_count = sum(1 for ln in stripped.splitlines() if ln.lstrip().startswith("```"))
    if fence_count % 2 == 1:
        return True

    non_empty = [ln.rstrip() for ln in stripped.splitlines() if ln.strip()]
    if not non_empty:
        return False
    last_line = non_empty[-1]

    if re.match(r"^#{1,6}\s+\S", last_line):
        return True

    table_lines: list[str] = []
    for ln in reversed(non_empty):
        if "|" in ln:
            table_lines.append(ln)
        else:
            break
    if table_lines:
        table_lines.reverse()
        sep_idx = next((i for i, ln in enumerate(table_lines) if _TABLE_SEP_RE.match(ln)), None)
        if sep_idx is not None:
            if sep_idx == len(table_lines) - 1:
                return True
            sep_line = table_lines[sep_idx].strip()
            expected_cols = len([c for c in sep_line.strip("|").split("|") if c.strip()])
            last_row = table_lines[-1].strip()
            if sep_line.endswith("|") and not last_row.endswith("|"):
                return True
            actual_cols = len(last_row.strip("|").split("|"))
            if expected_cols >= 2 and actual_cols < expected_cols:
                return True

    if len(stripped) >= 120 and "|" not in last_line:
        if last_line.endswith((",", ":", ";", "(", "[", "{", "—", "–", "/")):
            return True
        lower_last = last_line.lower()
        if any(lower_last.endswith(w) for w in _DANGLING_WORD_ENDINGS):
            return True

    return False


class _ProviderCommonMixin:
    """Shared config helpers, HTTP client lifecycle, error parsing, and system-message merger."""

    def _get_global_config(self) -> Dict[str, Any]:
        """Read the global LLM config from ``~/.codetrace/config.json``."""
        return load_user_config(get_user_config_path())

    def _prompt_custom_base_url(self) -> None:
        """Prompt for a custom endpoint base URL once and persist it cleanly."""
        print("\n🌐 No base_url configured for the custom provider.")
        if self.api_style == "anthropic":
            print("   Anthropic-style endpoints take the bare host (requests go to /v1/messages),")
            print("   e.g. https://api.anthropic.com")
        else:
            print("   OpenAI-compatible endpoints include the version path (requests go to")
            print("   /chat/completions), e.g. https://api.deepseek.com/v1")

        user_input = ""
        while not user_input:
            candidate = input("   Enter the API base URL: ").strip().rstrip("/")
            if not candidate:
                print("   A base URL is required. Press Ctrl+C to abort.")
                continue
            parsed = urlsplit(candidate)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
                print("   Unsupported or invalid URL (must start with http:// or https://).")
                continue
            user_input = candidate

        self.base_url = user_input
        self.config["base_url"] = self.base_url
        save_user_config(self.config, get_user_config_path())

    @property
    def client(self) -> httpx.AsyncClient:
        """Lazily initialize an httpx AsyncClient bound to the current event loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if getattr(self, "_client_loop", object()) is not loop or not hasattr(self, "_client_instance"):
            self._client_instance = self._build_client()
            self._client_loop = loop
        return self._client_instance

    async def _aclose_loop_client(self) -> None:
        """Close the loop-bound httpx.AsyncClient cleanly before its event loop closes."""
        client = getattr(self, "_client_instance", None)
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                pass
            delattr(self, "_client_instance")
            if hasattr(self, "_client_loop"):
                delattr(self, "_client_loop")

    def _build_client(self) -> httpx.AsyncClient:
        """Build an httpx.AsyncClient configured with provider auth headers and timeouts."""
        headers = {"Content-Type": "application/json"}

        if self.api_style == "anthropic":
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        host = (urlsplit(self.base_url).hostname or "").lower()
        if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
            headers["HTTP-Referer"] = OPENROUTER_REFERER
            headers["X-Title"] = OPENROUTER_TITLE

        read_timeout = (
            OLLAMA_READ_TIMEOUT_SECONDS
            if self.provider == "ollama"
            else CLOUD_READ_TIMEOUT_SECONDS
        )

        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(read_timeout, connect=CONNECT_TIMEOUT_SECONDS),
        )

    @staticmethod
    async def _raise_for_status_with_body(resp: httpx.Response) -> None:
        """Read the error response body before raising HTTPStatusError."""
        if resp.status_code >= 400:
            body = await resp.aread()
            try:
                detail = json.loads(body).get("error", {}).get("message", body.decode(errors="replace"))
            except Exception:
                detail = body.decode(errors="replace")
            raise httpx.HTTPStatusError(
                f"API error {resp.status_code}: {detail}",
                request=resp.request,
                response=resp,
            )

    @staticmethod
    def _merge_system_messages(messages: list[dict]) -> list[dict]:
        """Collapse consecutive system messages back into one for OpenAI/Ollama endpoints."""
        merged: list[dict] = []
        for msg in messages:
            if (
                msg.get("role") == "system"
                and merged
                and merged[-1].get("role") == "system"
                and isinstance(msg.get("content"), str)
                and isinstance(merged[-1].get("content"), str)
            ):
                merged[-1] = {
                    "role": "system",
                    "content": f"{merged[-1]['content']}\n\n{msg['content']}",
                }
            else:
                merged.append(msg)
        return merged
