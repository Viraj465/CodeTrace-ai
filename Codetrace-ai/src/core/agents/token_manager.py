"""
TokenBudgetManager: token counting, budgeting, and history compression.

Also re-exports model tier resolution, hardware probing, and usage tracking
primitives from :mod:`hardware_tier` and :mod:`usage_tracker` for compatibility.
"""

from __future__ import annotations

import logging

from ...config import ModelTier
from .hardware_tier import (
    _CACHE_TTL,
    _ctx_ceiling_for_vram,
    _tier_cache,
    _tier_from_context_window,
    _validated_ollama_root,
    detect_gpu_memory_mb,
    get_ollama_context,
    get_static_model_info,
    ollama_model_offloaded,
    recommended_num_ctx,
    resolve_tier,
)
from .usage_tracker import (
    SessionUsage,
    TurnUsage,
    _msg_has_tool_calls,
    count_messages_tokens,
    count_tokens,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ModelTier",
    "SessionUsage",
    "TokenBudgetManager",
    "TurnUsage",
    "_CACHE_TTL",
    "_ctx_ceiling_for_vram",
    "_msg_has_tool_calls",
    "_tier_cache",
    "_tier_from_context_window",
    "_validated_ollama_root",
    "count_messages_tokens",
    "count_tokens",
    "detect_gpu_memory_mb",
    "get_ollama_context",
    "get_static_model_info",
    "ollama_model_offloaded",
    "recommended_num_ctx",
    "resolve_tier",
]


class TokenBudgetManager:
    """
    Keeps the agentic loop inside its token budget.

    Tracks per-turn input/output tokens, trims oversized tool results before
    they hit the message list, and compresses history near the context limit.
    """

    def __init__(
        self,
        model_name: str,
        ollama_base_url: str | None = None,
        default_context_window: int | None = None,
        context_window_override: int | None = None,
        max_output_tokens_override: int | None = None,
    ):
        self.model_name = model_name
        self._count_model = model_name
        if ollama_base_url and not model_name.startswith(("ollama/", "ollama_chat/")):
            self._count_model = f"ollama/{model_name}"
        self.tier = resolve_tier(
            model_name=model_name,
            ollama_base_url=ollama_base_url,
            default_context_window=default_context_window,
            context_window_override=context_window_override,
            max_output_tokens_override=max_output_tokens_override,
        )
        self.session = SessionUsage()
        logger.debug(
            "TokenBudgetManager: model=%s tier=%s window=%d soft_budget=%d",
            model_name, self.tier.name, self.tier.context_window, self.tier.soft_budget,
        )

    def remaining_context(self, messages: list[dict]) -> int:
        """Return remaining input token headroom after reserving max_output_tokens."""
        tokens = count_messages_tokens(messages, self._count_model)
        return self.tier.context_window - tokens - self.tier.max_output_tokens

    def truncate_tool_result(
        self, result: str, tool_name: str = "", remaining: int | None = None
    ) -> str:
        """Cap tool output at min(tier.tool_result_cap, remaining) tokens."""
        cap = self.tier.tool_result_cap
        if remaining is not None and remaining < cap:
            cap = max(1, remaining)

        tokens = count_tokens(result, self._count_model)
        if tokens <= cap:
            return result

        char_limit = cap * 4
        truncated = result[:char_limit]
        removed = tokens - cap
        notice = (
            f"\n\n[TRUNCATED: {removed:,} tokens removed to fit context budget. "
            f"Tool: {tool_name or 'unknown'}. "
            f"Ask to 'read_file' specific sections if you need more.]"
        )
        logger.debug("Truncated tool result '%s': %d → %d tokens", tool_name, tokens, cap)
        return truncated + notice

    @staticmethod
    def _compact_older_tool_outputs(turn_pairs: list[list[dict]], max_chars: int = 600) -> bool:
        """Compact oversized tool outputs in completed older turns while keeping the latest turn intact."""
        changed = False
        for pair in turn_pairs[:-1]:
            for idx, msg in enumerate(pair):
                role = msg.get("role")
                content = msg.get("content")
                if role == "tool" and isinstance(content, str) and len(content) > max_chars:
                    updated = dict(msg)
                    updated["content"] = (
                        content[:240]
                        + "\n… [older turn tool output compacted to save context — re-run tool if exact lines needed]"
                    )
                    pair[idx] = updated
                    changed = True
                elif role == "user" and isinstance(content, list):
                    new_blocks = []
                    block_changed = False
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and isinstance(block.get("content"), str)
                            and len(block["content"]) > max_chars
                        ):
                            nb = dict(block)
                            nb["content"] = (
                                block["content"][:240]
                                + "\n… [older turn tool output compacted to save context — re-run tool if exact lines needed]"
                            )
                            new_blocks.append(nb)
                            block_changed = True
                        else:
                            new_blocks.append(block)
                    if block_changed:
                        updated = dict(msg)
                        updated["content"] = new_blocks
                        pair[idx] = updated
                        changed = True
        return changed

    def compress_history(
        self,
        messages: list[dict],
        keep_system: bool = True,
        keep_turns: int = 6,
    ) -> list[dict]:
        """Shrink message history until it fits within soft_budget / hard limit."""
        current_tokens = count_messages_tokens(messages, self._count_model)
        if current_tokens <= self.tier.soft_budget:
            return messages

        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        turn_pairs: list[list[dict]] = []
        current_pair: list[dict] = []
        for msg in non_system:
            current_pair.append(msg)
            if msg.get("role") == "assistant" and not _msg_has_tool_calls(msg):
                turn_pairs.append(current_pair)
                current_pair = []
        if current_pair:
            turn_pairs.append(current_pair)

        if len(turn_pairs) > 1 and self._compact_older_tool_outputs(turn_pairs):
            rebuilt = list(system_msgs)
            for pair in turn_pairs:
                rebuilt.extend(pair)
            current_tokens = count_messages_tokens(rebuilt, self._count_model)
            messages = rebuilt
            if current_tokens <= self.tier.soft_budget:
                return messages

        safe_hard_limit = self.tier.context_window - self.tier.max_output_tokens
        compressed = messages
        new_tokens = current_tokens

        while keep_turns >= 1:
            if len(turn_pairs) <= keep_turns:
                old_turns = []
                kept_turns = turn_pairs
            else:
                old_turns = turn_pairs[:-keep_turns]
                kept_turns = turn_pairs[-keep_turns:]

            if not old_turns:
                compressed = messages
            else:
                summary_lines = []
                for pair in old_turns:
                    for msg in pair:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        text = content if isinstance(content, str) else "[tool interaction]"
                        short = text[:120].replace("\n", " ")
                        if len(text) > 120:
                            short += "…"
                        summary_lines.append(f"[{role}]: {short}")

                summary_msg = {
                    "role": "user",
                    "content": (
                        "[Earlier conversation summary — detail omitted to save context]\n"
                        + "\n".join(summary_lines)
                    ),
                }
                summary_reply = {
                    "role": "assistant",
                    "content": "[Acknowledged — continuing from summary above]",
                }

                compressed = system_msgs + [summary_msg, summary_reply]
                for pair in kept_turns:
                    compressed.extend(pair)

            new_tokens = count_messages_tokens(compressed, self._count_model)
            if new_tokens <= self.tier.soft_budget:
                break

            if new_tokens > safe_hard_limit:
                if not old_turns and keep_turns <= 1:
                    break
                keep_turns -= 1
                continue
            break

        if new_tokens > safe_hard_limit:
            compressed = self._trim_largest_messages(compressed, safe_hard_limit)

        return compressed

    def _trim_largest_messages(self, messages: list[dict], limit: int) -> list[dict]:
        """Truncate the largest non-system string messages until under ``limit`` tokens."""
        trimmed = [dict(m) for m in messages]
        for _ in range(40):
            total = count_messages_tokens(trimmed, self._count_model)
            if total <= limit:
                break

            candidates = [
                (len(m.get("content") or ""), i)
                for i, m in enumerate(trimmed)
                if m.get("role") != "system" and isinstance(m.get("content"), str)
            ]
            if not candidates:
                break
            size, idx = max(candidates)
            if size < 400:
                break

            overshoot_chars = (total - limit) * 4
            keep = max(200, min(size - overshoot_chars, int(size * 0.66)))
            trimmed[idx]["content"] = (
                trimmed[idx]["content"][:keep]
                + "\n\n[TRUNCATED to fit the context window.]"
            )

        final = count_messages_tokens(trimmed, self._count_model)
        if final > limit:
            logger.warning(
                "Could not trim history under the hard limit: %d > %d tokens.",
                final, limit,
            )
        return trimmed

    def enforce_budget(self, messages: list[dict]) -> list[dict]:
        """Compress history pre-flight and log when near the context window."""
        compressed = self.compress_history(messages)
        tokens = count_messages_tokens(compressed, self._count_model)

        remaining = self.tier.context_window - tokens
        if remaining < 2_048:
            logger.warning(
                "Context nearly full: %d/%d tokens used, %d remaining.",
                tokens, self.tier.context_window, remaining,
            )
        return compressed

    def record_iteration(
        self,
        turn: TurnUsage,
        messages_sent_this_iter: list[dict],
        response_data: dict | None,
        output_text_this_iter: str,
        api_style: str = "",
    ) -> None:
        """Append one iteration's billed/estimated input/output to ``turn``."""
        usage_data: dict = {}
        if isinstance(response_data, dict):
            usage_data = response_data.get("usage") or response_data

        input_tokens = usage_data.get("prompt_tokens")
        if input_tokens is None:
            input_tokens = usage_data.get("input_tokens")
        output_tokens = usage_data.get("completion_tokens")
        if output_tokens is None:
            output_tokens = usage_data.get("output_tokens")

        cache_read = usage_data.get("cache_read_input_tokens")
        cache_write = usage_data.get("cache_creation_input_tokens")
        if cache_read is not None or cache_write is not None:
            cache_read = int(cache_read or 0)
            cache_write = int(cache_write or 0)
            if input_tokens is not None:
                input_tokens = int(input_tokens) + cache_read + cache_write
        else:
            details = usage_data.get("prompt_tokens_details") or {}
            cache_read = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
            cache_write = 0

        if input_tokens is None:
            input_tokens = count_messages_tokens(messages_sent_this_iter, self._count_model)
        if output_tokens is None:
            output_tokens = count_tokens(output_text_this_iter, self._count_model)

        turn.add_iteration(input_tokens, output_tokens, cache_read, cache_write)

    def finalize_turn(self, turn: TurnUsage, tool_call_count: int = 0) -> TurnUsage:
        """Stamp the final tool-call count onto ``turn`` and return it."""
        turn.tool_calls = tool_call_count
        return turn
