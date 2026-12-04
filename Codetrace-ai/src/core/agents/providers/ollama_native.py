"""Ollama native /api/chat adapter and adaptive GPU num_ctx management."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any

import httpx

from ....constants import DEFAULT_OLLAMA_CTX_BACKOFF, DEFAULT_OLLAMA_MIN_CTX, OOM_MARKERS
from ...ollama_locator import (
    UNABLE_TO_LOCATE_MANIFEST_MSG,
    boot_local_ollama_with_manifests_async,
    is_local_ollama_url,
)
from ..token_manager import _tier_from_context_window, ollama_model_offloaded, recommended_num_ctx
from .common import _normalize_text_content

logger = logging.getLogger(__name__)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json|tool_code|tool_call)?\s*\r?\n(\{.*?\})\s*\r?\n```", re.DOTALL)


def _ollama_output_cap(num_ctx: int) -> int:
    """Give 8K/16K Ollama windows enough completion headroom to finish full answers."""
    if num_ctx >= 8_192:
        return min(4_096, max(2_048, num_ctx // 4))
    return max(1_024, num_ctx // 4)


def _extract_inline_ollama_tool_calls(
    text: str,
    valid_tool_names: set[str],
) -> tuple[list[dict], str]:
    """
    Rescue tool calls emitted as inline JSON text by local open-weight models
    that wrote prose before calling a tool instead of populating ``message.tool_calls``.
    """
    if not text or not valid_tool_names or '"name"' not in text:
        return [], text

    extracted: list[dict] = []
    spans_to_strip: list[tuple[int, int]] = []

    def _try_parse_call(raw_json: str, span: tuple[int, int]) -> None:
        try:
            obj = json.loads(raw_json)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        fn_block = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = fn_block.get("name")
        if not isinstance(name, str) or name not in valid_tool_names:
            return
        raw_args = fn_block.get("arguments", fn_block.get("parameters", {}))
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except Exception:
                return
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            return

        # Guard against degenerate 1000+ char hallucinated regex patterns from small quantized models
        if name == "grep_codebase" and isinstance(args.get("pattern"), str) and len(args["pattern"]) > 240:
            return

        extracted.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "name": name,
            "args": args,
            "thought_signature": "",
        })
        spans_to_strip.append(span)

    for pat in (_TOOL_CALL_TAG_RE, _FENCED_JSON_RE):
        for match in pat.finditer(text):
            _try_parse_call(match.group(1), match.span())

    if not extracted:
        decoder = json.JSONDecoder()
        idx = 0
        while True:
            brace = text.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end = decoder.raw_decode(text, brace)
            except json.JSONDecodeError:
                idx = brace + 1
                continue
            if isinstance(obj, dict):
                _try_parse_call(text[brace:end], (brace, end))
            idx = max(brace + 1, end)

    if not extracted:
        return [], text

    cleaned_parts: list[str] = []
    cursor = 0
    for start, end in sorted(spans_to_strip):
        if start < cursor:
            continue
        cleaned_parts.append(text[cursor:start])
        cursor = end
    cleaned_parts.append(text[cursor:])
    return extracted, "".join(cleaned_parts).strip()


class _OllamaNativeMixin:
    """Native Ollama ``/api/chat`` transport, NDJSON streaming, and OOM backoff."""

    _OOM_MARKERS = OOM_MARKERS

    def _init_ollama_settings(self) -> None:
        """Configure native Ollama endpoint URL, hardware-safe ``num_ctx``, and backoff."""
        root = self.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        self._ollama_native_url = f"{root}/api/chat"

        model_window = self.budget.tier.context_window
        chosen, detail = recommended_num_ctx(model_window)
        source = f"auto-detected ({detail})"

        cfg_ctx = self.config.get("ollama_num_ctx")
        if isinstance(cfg_ctx, int) and cfg_ctx > 0:
            chosen, source = cfg_ctx, "saved config (codetrace set-ctx)"

        env_ctx = os.getenv("CODETRACE_OLLAMA_NUM_CTX")
        if env_ctx and env_ctx.strip().isdigit() and int(env_ctx) > 0:
            chosen, source = int(env_ctx), "env CODETRACE_OLLAMA_NUM_CTX"

        self._ollama_num_ctx = chosen
        self._ollama_ctx_source = source
        self._ollama_min_ctx = DEFAULT_OLLAMA_MIN_CTX * 2
        backoff = self.config.get("ollama_ctx_backoff", DEFAULT_OLLAMA_CTX_BACKOFF)
        try:
            backoff = float(backoff)
        except (TypeError, ValueError):
            backoff = DEFAULT_OLLAMA_CTX_BACKOFF
        self._ollama_ctx_backoff = min(0.9, max(0.25, backoff))
        self.budget.tier = _tier_from_context_window(chosen, _ollama_output_cap(chosen))

        cfg_keep = self.config.get("ollama_keep_alive")
        if isinstance(cfg_keep, str) and cfg_keep.strip():
            self._ollama_keep_alive = cfg_keep.strip()

        logger.info(
            "Ollama num_ctx=%d via %s (model window %d); keep_alive=%s",
            chosen, source, model_window, self._ollama_keep_alive,
        )

    def _to_ollama_messages(self, messages: list[dict]) -> list[dict]:
        """Convert OpenAI-shaped history into Ollama's native ``/api/chat`` shape."""
        out: list[dict] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                native_calls = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    raw = fn.get("arguments")
                    if isinstance(raw, str):
                        try:
                            args = json.loads(raw or "{}")
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    elif isinstance(raw, dict):
                        args = raw
                    else:
                        args = {}
                    native_calls.append(
                        {"function": {"name": fn.get("name", ""), "arguments": args}}
                    )
                out.append({
                    "role": "assistant",
                    "content": _normalize_text_content(msg.get("content")),
                    "tool_calls": native_calls,
                })
            elif role == "tool":
                out.append({
                    "role": "tool",
                    "content": _normalize_text_content(msg.get("content")),
                })
            else:
                content = msg.get("content")
                out.append({
                    "role": role,
                    "content": content if isinstance(content, str)
                    else _normalize_text_content(content),
                })
        return out

    def _ollama_payload(self, messages: list[dict], stream: bool, force_text: bool) -> dict:
        """Build the native ``/api/chat`` request body with ``num_ctx`` pinned."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_ollama_messages(
                self._merge_system_messages(messages)
            ),
            "stream": stream,
            "keep_alive": self._ollama_keep_alive,
            "options": {
                "temperature": self._temperature,
                "num_ctx": self._ollama_num_ctx,
                "num_predict": self.budget.tier.max_output_tokens,
                "repeat_penalty": 1.1,
            },
        }
        if not force_text:
            payload["tools"] = self._sanitized_tool_schemas
        return payload

    @staticmethod
    def _ollama_tool_call(tc: dict) -> dict:
        """Normalize one native Ollama tool call into the loop's canonical shape."""
        fn = tc.get("function", {})
        raw = fn.get("arguments")
        if isinstance(raw, str):
            try:
                args = json.loads(raw or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
        elif isinstance(raw, dict):
            args = raw
        else:
            args = {}
        return {
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
            "name": fn.get("name", ""),
            "args": args,
            "thought_signature": "",
        }

    async def _ollama_completion(self, messages: list[dict], force_text: bool = False) -> dict:
        """Send a non-streaming native Ollama ``/api/chat`` request."""
        payload = self._ollama_payload(messages, stream=False, force_text=force_text)
        try:
            resp = await self.client.post(self._ollama_native_url, json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if is_local_ollama_url(self.base_url):
                booted, root = await boot_local_ollama_with_manifests_async(self.base_url)
                if booted:
                    resp = await self.client.post(self._ollama_native_url, json=payload)
                elif root is None:
                    raise RuntimeError(UNABLE_TO_LOCATE_MANIFEST_MSG) from exc
                else:
                    raise
            else:
                raise
        await self._raise_for_status_with_body(resp)
        data = resp.json()
        if "message" not in data:
            err = data.get("error") or str(data)
            raise RuntimeError(f"Ollama returned no message: {err}")
        data.setdefault("usage", {
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
        })
        return data

    def _valid_tool_names(self) -> set[str]:
        return {
            s["function"]["name"]
            for s in getattr(self, "tool_schemas", []) or []
            if isinstance(s, dict) and isinstance(s.get("function"), dict) and "name" in s["function"]
        }

    def _parse_ollama_response(self, data: dict):
        """Parse a non-streamed native Ollama response into ``(tool_calls, text)``."""
        msg = data.get("message") or {}
        text = msg.get("content") or ""
        tool_calls = [self._ollama_tool_call(tc) for tc in msg.get("tool_calls") or []]
        if not tool_calls and text:
            rescued, cleaned = _extract_inline_ollama_tool_calls(text, self._valid_tool_names())
            if rescued:
                return rescued, cleaned
        return tool_calls, text

    async def _stream_ollama(self, messages: list[dict], force_text: bool = False):
        """Stream native ``/api/chat`` NDJSON chunks as normalized loop events."""
        payload = self._ollama_payload(messages, stream=True, force_text=force_text)
        for attempt in range(2):
            try:
                saw_native_tool = False
                content_acc: list[str] = []
                async with self.client.stream("POST", self._ollama_native_url, json=payload) as resp:
                    await self._raise_for_status_with_body(resp)
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        msg = chunk.get("message") or {}
                        if msg.get("thinking"):
                            yield {"type": "reasoning_delta", "text": msg["thinking"]}
                        if msg.get("content"):
                            content_acc.append(msg["content"])
                            yield {"type": "content_delta", "text": msg["content"]}
                        for tc in msg.get("tool_calls") or []:
                            saw_native_tool = True
                            yield {"type": "tool_call", **self._ollama_tool_call(tc)}

                        if chunk.get("done"):
                            if not force_text and not saw_native_tool and content_acc:
                                rescued, _ = _extract_inline_ollama_tool_calls(
                                    "".join(content_acc), self._valid_tool_names()
                                )
                                for rtc in rescued:
                                    yield {"type": "tool_call", **rtc}
                            if (
                                chunk.get("prompt_eval_count") is not None
                                or chunk.get("eval_count") is not None
                            ):
                                yield {
                                    "type": "usage",
                                    "usage": {
                                        "prompt_tokens": chunk.get("prompt_eval_count"),
                                        "completion_tokens": chunk.get("eval_count"),
                                    },
                                }
                            done_reason = str(chunk.get("done_reason") or "stop")
                            yield {"type": "finish", "reason": done_reason}
                            break
                return
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt == 0 and is_local_ollama_url(self.base_url):
                    booted, root = await boot_local_ollama_with_manifests_async(self.base_url)
                    if booted:
                        continue
                    if root is None:
                        raise RuntimeError(UNABLE_TO_LOCATE_MANIFEST_MSG) from exc
                raise

    def _is_oom_error(self, exc: Exception) -> bool:
        """True if an exception looks like a GPU/host memory-allocation failure."""
        msg = str(exc).lower()
        return any(marker in msg for marker in self._OOM_MARKERS)

    def _lower_ollama_ctx(self) -> tuple[int, int] | None:
        """Lower ``num_ctx`` by backoff factor (floored at ``_ollama_min_ctx``)."""
        old = self._ollama_num_ctx
        new = max(self._ollama_min_ctx, int(old * self._ollama_ctx_backoff))
        if new >= old:
            return None
        self._ollama_num_ctx = new
        self._ollama_ctx_source = "auto-lowered (memory pressure)"
        self.budget.tier = _tier_from_context_window(new, _ollama_output_cap(new))
        logger.warning("Ollama num_ctx lowered %d -> %d (memory pressure)", old, new)
        return old, new

    def _autotune_ollama_after_turn(self) -> str | None:
        """Check between turns whether Ollama spilled to CPU and step down ``num_ctx``."""
        if not self._is_ollama or self._ollama_num_ctx <= self._ollama_min_ctx:
            return None
        if ollama_model_offloaded(self.model, self.base_url):
            res = self._lower_ollama_ctx()
            if res:
                old, new = res
                return (
                    f"Detected GPU memory spill to CPU — lowered the context "
                    f"window {old:,} → {new:,} tokens for the next turn to keep "
                    f"responses fast."
                )
        return None
