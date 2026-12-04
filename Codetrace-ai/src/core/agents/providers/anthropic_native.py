"""Anthropic native /v1/messages API adapter."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class _AnthropicNativeMixin:
    """Anthropic Messages API completion, prompt-caching split, and SSE streaming."""

    def _split_system_messages(self, messages: list[dict]):
        """Lift system messages to top-level cached blocks and return ``(system_blocks, conversation)``."""
        system_blocks: list[dict] = []
        conversation = []
        for msg in messages:
            if msg["role"] == "system":
                system_blocks.append({"type": "text", "text": msg["content"]})
            else:
                conversation.append(msg)

        for block in system_blocks[:-1]:
            block["cache_control"] = {"type": "ephemeral"}

        return system_blocks, conversation

    async def _anthropic_completion(
        self,
        messages: list[dict],
        stream: bool = False,
        force_text: bool = False,
    ):
        """Send a completion request to Anthropic's native ``/v1/messages`` endpoint."""
        system_blocks, conversation = self._split_system_messages(messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_blocks,
            "messages": conversation,
            "max_tokens": self.budget.tier.max_output_tokens,
            "temperature": self._temperature,
        }
        if not force_text and self.anthropic_tool_schemas:
            payload["tools"] = self.anthropic_tool_schemas
            payload["tool_choice"] = {"type": "auto"}

        if stream:
            payload["stream"] = True
            return self.client.stream("POST", "/v1/messages", json=payload)

        resp = await self.client.post("/v1/messages", json=payload)
        await self._raise_for_status_with_body(resp)
        return resp.json()

    def _parse_anthropic_response(self, data: dict):
        """Parse a non-streamed Anthropic response into ``(tool_calls, text)``."""
        text_parts = []
        tool_calls = []

        for block in data.get("content", []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "args": block.get("input") if isinstance(block.get("input"), dict) else {},
                })
        return tool_calls, "".join(text_parts)

    async def _stream_anthropic(self, messages: list[dict], force_text: bool = False):
        """Stream an Anthropic completion, yielding normalized delta/tool/usage events."""
        system_blocks, conversation = self._split_system_messages(messages)
        tool_calls_acc: dict[int, dict] = {}
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_blocks,
            "messages": conversation,
            "max_tokens": self.budget.tier.max_output_tokens,
            "temperature": self._temperature,
            "stream": True,
        }
        if not force_text and self.anthropic_tool_schemas:
            payload["tools"] = self.anthropic_tool_schemas
            payload["tool_choice"] = {"type": "auto"}

        async with self.client.stream(
            "POST", "/v1/messages",
            json=payload,
        ) as resp:
            await self._raise_for_status_with_body(resp)
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data: "):
                    continue

                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue

                etype = event.get("type", "")

                if etype == "content_block_start":
                    block = event.get("content_block") or {}
                    idx = event.get("index")
                    if idx is not None and block.get("type") == "tool_use":
                        tool_calls_acc[idx] = {
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "input_json": "",
                        }
                elif etype == "message_start":
                    usage = (event.get("message") or {}).get("usage")
                    if usage is not None:
                        yield {"type": "usage", "usage": usage}

                elif etype == "message_delta":
                    yield {"type": "usage", "usage": event.get("usage", {})}

                elif etype == "content_block_delta":
                    idx = event.get("index")
                    delta = event.get("delta") or {}
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            yield {"type": "content_delta", "text": text}
                    elif dtype == "input_json_delta":
                        if idx in tool_calls_acc:
                            tool_calls_acc[idx]["input_json"] += delta.get("partial_json", "")

                elif etype == "message_stop":
                    break

        for idx in sorted(tool_calls_acc):
            tc = tool_calls_acc[idx]
            raw_json = tc.get("input_json", "")
            args: dict[str, Any] = {}
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        args = parsed
                except json.JSONDecodeError:
                    logger.warning(
                        "Failed to decode Anthropic tool_use JSON for '%s'; defaulting to empty args.",
                        tc.get("name", ""),
                    )
            yield {
                "type": "tool_call",
                "id": tc["id"],
                "name": tc["name"],
                "args": args,
            }
