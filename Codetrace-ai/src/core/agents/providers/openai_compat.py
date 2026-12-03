"""OpenAI-compatible /chat/completions completion and streaming adapter."""

from __future__ import annotations

import json
import uuid
from typing import Any


class _OpenAICompatMixin:
    """OpenAI-compatible completion, response parsing, and SSE streaming."""

    async def _openai_completion(
        self,
        messages: list[dict],
        stream: bool = False,
        force_text: bool = False,
    ):
        """Send a completion request to an OpenAI-compatible ``/chat/completions`` endpoint."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._merge_system_messages(messages),
            "temperature": self._temperature,
            "max_tokens": self.budget.tier.max_output_tokens,
        }
        if self._sanitized_tool_schemas:
            payload["tools"] = self._sanitized_tool_schemas
            payload["tool_choice"] = "none" if force_text else "auto"

        if stream:
            payload["stream"] = True
            return self.client.stream("POST", "/chat/completions", json=payload)

        resp = await self.client.post("/chat/completions", json=payload)
        await self._raise_for_status_with_body(resp)
        return resp.json()

    @staticmethod
    def _extract_thought_signature(tc: dict) -> str:
        """Extract Gemini ``thought_signature`` from tool-call or message metadata."""
        if not isinstance(tc, dict):
            return ""

        sig_keys = ("thought_signature", "thoughtSignature", "thought-signature")
        for key in sig_keys:
            val = tc.get(key)
            if val and isinstance(val, str):
                return val

        fn = tc.get("function")
        if isinstance(fn, dict):
            for key in sig_keys:
                val = fn.get(key)
                if val and isinstance(val, str):
                    return val
            extra = fn.get("extra_content")
            if isinstance(extra, dict):
                google = extra.get("google")
                if isinstance(google, dict):
                    for key in sig_keys:
                        val = google.get(key)
                        if val and isinstance(val, str):
                            return val

        extra = tc.get("extra_content")
        if isinstance(extra, dict):
            google = extra.get("google")
            if isinstance(google, dict):
                for key in sig_keys:
                    val = google.get(key)
                    if val and isinstance(val, str):
                        return val

        return ""

    def _parse_openai_response(self, data: dict):
        """Parse a non-streamed OpenAI-compatible response into ``(tool_calls, text)``."""
        choices = data.get("choices") or []
        if not choices:
            error_msg = data.get("error", {}).get("message", "") or str(data)
            raise RuntimeError(f"LLM returned no choices: {error_msg}")

        choice = choices[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""

        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            raw_args = tc.get("function", {}).get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                args = {}
            sig = self._extract_thought_signature(tc)
            tool_calls.append({
                "id": tc.get("id", ""),
                "name": tc.get("function", {}).get("name", ""),
                "args": args,
                "thought_signature": sig,
            })

        if tool_calls and not any(tc["thought_signature"] for tc in tool_calls):
            msg_sig = self._extract_thought_signature(msg)
            if msg_sig:
                tool_calls[0]["thought_signature"] = msg_sig

        return tool_calls, text

    def _build_openai_tool_calls(self, tool_calls: list[dict]) -> list[dict]:
        """Rebuild the assistant ``tool_calls`` payload, preserving thought signatures."""
        entries: list[dict] = []
        for tc in tool_calls:
            entry: dict[str, Any] = {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["args"]),
                },
            }
            sig = tc.get("thought_signature")
            if sig:
                entry["extra_content"] = {"google": {"thought_signature": sig}}
            entries.append(entry)
        return entries

    async def _stream_openai(self, messages: list[dict], force_text: bool = False):
        """Stream an OpenAI-compatible completion, yielding normalized delta/tool events."""
        tool_calls_acc: dict[int, dict] = {}
        active_index = 0
        stream_level_sig = ""
        finish_reason = ""

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._merge_system_messages(messages),
            "temperature": self._temperature,
            "max_tokens": self.budget.tier.max_output_tokens,
            "stream": True,
        }
        if self.provider in {"openai", "gemini", "openrouter", "groq"}:
            payload["stream_options"] = {"include_usage": True}
        if self._sanitized_tool_schemas:
            payload["tools"] = self._sanitized_tool_schemas
            payload["tool_choice"] = "none" if force_text else "auto"

        async with self.client.stream(
            "POST", "/chat/completions",
            json=payload,
        ) as resp:
            await self._raise_for_status_with_body(resp)

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].lstrip()
                if data.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    yield {"type": "usage", "usage": chunk["usage"]}

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                choice0 = choices[0]
                if choice0.get("finish_reason"):
                    finish_reason = str(choice0["finish_reason"])
                delta = choice0.get("delta", {})

                reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning_delta, str) and reasoning_delta:
                    yield {"type": "reasoning_delta", "text": reasoning_delta}

                if delta.get("content"):
                    yield {"type": "content_delta", "text": delta["content"]}

                delta_sig = self._extract_thought_signature(delta)
                if delta_sig:
                    stream_level_sig = delta_sig

                for tc_chunk in delta.get("tool_calls", []):
                    idx = tc_chunk.get("index")
                    if idx is None:
                        idx = active_index
                    else:
                        active_index = idx

                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {
                            "id": "", "name": "", "arguments": "",
                            "thought_signature": "",
                        }

                    acc = tool_calls_acc[idx]
                    if "id" in tc_chunk and tc_chunk["id"]:
                        acc["id"] = tc_chunk["id"]

                    fn = tc_chunk.get("function", {})
                    if "name" in fn and fn["name"]:
                        acc["name"] = fn["name"]
                    if "arguments" in fn:
                        acc["arguments"] += fn["arguments"]

                    sig = self._extract_thought_signature(tc_chunk)
                    if sig:
                        acc["thought_signature"] += sig

        if stream_level_sig and tool_calls_acc and not any(
            tc.get("thought_signature") for tc in tool_calls_acc.values()
        ):
            first_idx = sorted(tool_calls_acc)[0]
            tool_calls_acc[first_idx]["thought_signature"] = stream_level_sig

        for idx in sorted(tool_calls_acc):
            tc = tool_calls_acc[idx]
            call_id = tc["id"] or f"call_{uuid.uuid4().hex[:8]}"
            raw_args = tc.get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                args = {}

            yield {
                "type": "tool_call",
                "id": call_id,
                "name": tc["name"],
                "args": args,
                "thought_signature": tc.get("thought_signature", ""),
            }

        if finish_reason:
            yield {"type": "finish", "reason": finish_reason}
