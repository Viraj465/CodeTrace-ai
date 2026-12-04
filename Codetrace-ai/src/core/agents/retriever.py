"""
Agent Orchestrator — the reasoning engine that drives the agentic loop.

Built straight on httpx: tool calls run locally and the LLM is reached over
HTTP via modular provider mixins (OpenAI-compatible, Ollama native, Anthropic
native) combined with context building and output governance.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
from typing import Dict, Generator
from urllib.parse import urlsplit

from ...backend.vector_store import VectorStore
from ...constants import (
    WRITE_MIN_TOKENS_PER_TOOL,
    WRITE_PROTOCOL_RESERVE_TOKENS,
)
from ..graph.builder import CodeGraph
from .context_builder import _ContextBuilderMixin
from .output_normalizer import OutputNormalizer
from .providers import (
    PROVIDER_REGISTRY,
    SUPPORTED_API_STYLES,
    TOOL_THOUGHT_TEMPLATES,
    _AnthropicNativeMixin,
    _DEFAULT_TEMPERATURE,
    _EXC_HINTS,
    _KEYLESS_PROVIDERS,
    _OllamaNativeMixin,
    _OpenAICompatMixin,
    _PROVIDER_TEMPERATURE,
    _ProviderCommonMixin,
    _STRICT_SCHEMA_PROVIDERS,
    _humanize_tool_call,
    _is_response_incomplete,
    _normalize_text_content,
    describe_exception,
)
from .token_manager import TokenBudgetManager, TurnUsage
from .tools import (
    create_anthropic_tool_schemas,
    create_tool_schemas,
    dispatch_tool,
)
from .trajectory_watchdog import TrajectoryWatchdog
from .verify_gate import InspectionLedger, bind_inspection_ledger

logger = logging.getLogger(__name__)

__all__ = [
    "AgentOrchestrator",
    "PROVIDER_REGISTRY",
    "SUPPORTED_API_STYLES",
    "TOOL_THOUGHT_TEMPLATES",
    "_DEFAULT_TEMPERATURE",
    "_EXC_HINTS",
    "_KEYLESS_PROVIDERS",
    "_PROVIDER_TEMPERATURE",
    "_STRICT_SCHEMA_PROVIDERS",
    "_humanize_tool_call",
    "_normalize_text_content",
    "describe_exception",
]


class AgentOrchestrator(
    _ContextBuilderMixin,
    _ProviderCommonMixin,
    _OpenAICompatMixin,
    _OllamaNativeMixin,
    _AnthropicNativeMixin,
):
    """Tool-calling agent loop driven by direct httpx calls across providers."""

    def __init__(self, vector_store: VectorStore, graph: CodeGraph):
        self.vector_store = vector_store
        self.graph = graph
        self.recursion_limit = int(os.getenv("CODETRACE_RECURSION_LIMIT", "60"))

        self.config = self._get_global_config()
        self.provider = self.config.get("provider", "").lower()
        self.api_key = self.config.get("api_key", "")

        provider_info = PROVIDER_REGISTRY.get(self.provider)
        if not provider_info:
            raise ValueError(
                f"Unsupported provider: '{self.provider}'. "
                f"Available: {', '.join(sorted(PROVIDER_REGISTRY))}"
            )

        self.api_style = provider_info["api_style"]
        self.model = self.config.get("model_name", "") or provider_info["default_model"]
        self.base_url = (self.config.get("base_url", "") or provider_info["base_url"]).strip()

        if self.provider == "custom":
            style = str(self.config.get("api_style", "") or "").strip().lower()
            if style:
                if style not in SUPPORTED_API_STYLES:
                    raise ValueError(
                        f"Unsupported api_style '{style}' for the custom provider. "
                        f"Supported: {', '.join(SUPPORTED_API_STYLES)}. "
                        "Fix it with 'codetrace config'."
                    )
                self.api_style = style

        if not self.api_key and self.provider not in _KEYLESS_PROVIDERS:
            raise ValueError(f"API key missing for provider: {self.provider}")

        if self.provider == "custom" and not self.base_url:
            self._prompt_custom_base_url()

        parsed_url = urlsplit(self.base_url)
        if (
            parsed_url.scheme.lower() not in {"http", "https"}
            or not parsed_url.netloc
            or not parsed_url.hostname
        ):
            raise ValueError(
                f"Invalid or unsupported base_url for provider '{self.provider}': {self.base_url!r}"
            )

        if not self.model:
            raise ValueError(
                f"No model configured for provider '{self.provider}'. "
                "Set one with 'codetrace config'."
            )

        self.tool_schemas = create_tool_schemas()
        self.anthropic_tool_schemas = (
            create_anthropic_tool_schemas() if self.api_style == "anthropic" else None
        )
        self._sanitized_tool_schemas = self._sanitize_tools_for_provider(self.tool_schemas)
        self._temperature = _PROVIDER_TEMPERATURE.get(self.provider, _DEFAULT_TEMPERATURE)

        ollama_url = self.base_url if self.provider == "ollama" else None
        default_ctx = self.config.get("default_context_window")
        if not (isinstance(default_ctx, int) and default_ctx > 0):
            env_dc = os.getenv("CODETRACE_DEFAULT_CONTEXT_WINDOW")
            if env_dc and env_dc.strip().isdigit() and int(env_dc) > 0:
                default_ctx = int(env_dc)
            else:
                default_ctx = None

        def _positive_int(value) -> int | None:
            return value if isinstance(value, int) and value > 0 else None

        configured_context_window = _positive_int(self.config.get("context_window"))
        configured_max_output = _positive_int(self.config.get("max_output_tokens"))
        if self.provider == "ollama":
            default_ctx = None
            configured_context_window = None
            configured_max_output = None

        self.budget = TokenBudgetManager(
            model_name=self.model,
            ollama_base_url=ollama_url,
            default_context_window=default_ctx,
            context_window_override=configured_context_window,
            max_output_tokens_override=configured_max_output,
        )
        self.output_normalizer = None

        self._is_ollama = self.provider == "ollama"
        self._ollama_native_url = ""
        self._ollama_num_ctx = 0
        self._ollama_keep_alive = "30m"
        if self._is_ollama:
            self._init_ollama_settings()

        self.output_normalizer = OutputNormalizer(tier=self.budget.tier.name)
        self._auto_index_cache: Dict[tuple, str] = {}
        self._session_ledger = InspectionLedger()
        self._last_ledger = self._session_ledger
        self._last_watchdog: TrajectoryWatchdog | None = None

    def _active_ledger(self) -> InspectionLedger:
        ledger = getattr(self, "_session_ledger", None)
        if ledger is None:
            ledger = InspectionLedger()
            self._session_ledger = ledger
        return ledger

    def _tool_result_budget(self, messages: list[dict], tool_count: int) -> int | None:
        """Share remaining input headroom fairly across all tool calls in this iteration."""
        remaining = self.budget.remaining_context(messages)
        available = remaining - WRITE_PROTOCOL_RESERVE_TOKENS
        if available < WRITE_MIN_TOKENS_PER_TOOL * tool_count:
            return None
        return available // tool_count

    @staticmethod
    def _queue_continuation(messages: list[dict], chunk_text: str, after_tool: bool = False) -> None:
        if chunk_text:
            messages.append({"role": "assistant", "content": chunk_text})
        prompt = (
            "Continue directly from the exact point where your earlier Markdown response "
            "stopped, incorporating the latest tool output without repeating prior text."
            if after_tool
            else "Your previous response cut off mid-output. Continue directly from the "
            "exact character/line where you stopped without repeating any earlier text."
        )
        messages.append({"role": "user", "content": prompt})

    async def _run_agent_loop(self, messages: list[dict]) -> tuple[str, TurnUsage]:
        """Run the non-streaming tool-calling loop and return ``(final_text, TurnUsage)``."""
        total_tool_calls, had_tool_calls, force_text, continuations = 0, False, False, 0
        accumulated_parts: list[str] = []
        turn_usage = self.budget.session.new_turn()
        watchdog = TrajectoryWatchdog()
        ledger = self._active_ledger()
        self._last_watchdog, self._last_ledger = watchdog, ledger

        for _ in range(self.recursion_limit):
            messages = self.budget.enforce_budget(messages)
            iter_messages, finish_reason = list(messages), ""

            try:
                if self.api_style == "anthropic":
                    data = await self._anthropic_completion(messages, force_text=force_text)
                    tool_calls, text = self._parse_anthropic_response(data)
                    finish_reason = str(data.get("stop_reason") or "")
                elif self._is_ollama:
                    data = await self._ollama_completion(messages, force_text=force_text)
                    tool_calls, text = self._parse_ollama_response(data)
                    finish_reason = str(data.get("done_reason") or "")
                else:
                    data = await self._openai_completion(messages, force_text=force_text)
                    tool_calls, text = self._parse_openai_response(data)
                    choices = data.get("choices") or []
                    if choices:
                        finish_reason = str(choices[0].get("finish_reason") or "")
            except Exception as exc:
                if self._is_ollama and self._is_oom_error(exc) and self._lower_ollama_ctx():
                    continue
                raise

            self.budget.record_iteration(turn_usage, iter_messages, data, text or "", self.api_style)
            if not tool_calls:
                if not text and had_tool_calls and not force_text:
                    force_text = True
                    continue
                if text:
                    accumulated_parts.append(text)
                combined = "".join(accumulated_parts)
                if continuations < 3 and _is_response_incomplete(combined, finish_reason):
                    continuations += 1
                    force_text = True
                    self._queue_continuation(messages, text or "")
                    continue
                self.budget.finalize_turn(turn_usage, total_tool_calls)
                self._autotune_ollama_after_turn()
                normalized = self.output_normalizer.normalize(combined)
                self._evaluate_governance(normalized)
                return normalized, turn_usage

            force_text, had_tool_calls = False, True
            total_tool_calls += len(tool_calls)

            remaining = self.budget.remaining_context(messages)
            tool_result_budget = self._tool_result_budget(messages, len(tool_calls))
            if tool_result_budget is None:
                logger.warning("Context nearly exhausted (%d tokens remaining); skipping tool dispatch.", remaining)
                self.budget.finalize_turn(turn_usage, total_tool_calls)
                fallback = "".join(accumulated_parts) or text or (
                    "⚠️ Context window nearly full — please narrow your query."
                )
                return self.output_normalizer.normalize(fallback), turn_usage

            if self._append_tool_round(messages, text, tool_calls, tool_result_budget, watchdog, ledger):
                force_text = True

            if self.budget.remaining_context(messages) < 0:
                logger.warning("Context window exhausted after tool dispatch; ending turn early.")
                self.budget.finalize_turn(turn_usage, total_tool_calls)
                fallback = "".join(accumulated_parts) or text or (
                    "⚠️ Context window exhausted — start a new query to continue."
                )
                return self.output_normalizer.normalize(fallback), turn_usage

        self.budget.finalize_turn(turn_usage, total_tool_calls)
        return "⚠️ Reached maximum reasoning steps. Please try a more specific query.", turn_usage

    def _append_tool_messages(self, messages: list[dict], text: str, tool_calls: list[dict], results: list[str]) -> None:
        """Append assistant tool-call message and formatted tool-result messages."""
        if self.api_style == "anthropic":
            assistant_content = [{"type": "text", "text": text}] if text else []
            for tc in tool_calls:
                assistant_content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
            messages.append({"role": "assistant", "content": assistant_content})
            messages.append({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tc["id"], "content": res} for tc, res in zip(tool_calls, results)],
            })
            return

        messages.append({"role": "assistant", "content": text or None, "tool_calls": self._build_openai_tool_calls(tool_calls)})
        for tc, res in zip(tool_calls, results):
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res})

    def _append_tool_round(
        self,
        messages: list[dict],
        text: str,
        tool_calls: list[dict],
        tool_result_budget: int,
        watchdog: TrajectoryWatchdog | None = None,
        ledger: InspectionLedger | None = None,
    ) -> bool:
        """Dispatch tool calls synchronously under the watchdog & inspection ledger."""
        wd = watchdog or TrajectoryWatchdog()
        active_ledger = ledger or self._active_ledger()
        results: list[str] = []
        with bind_inspection_ledger(active_ledger):
            for tc in tool_calls:
                dup = wd.check_call(tc["name"], tc["args"])
                raw = dup if dup is not None else dispatch_tool(tc["name"], tc["args"], self.vector_store, self.graph)
                results.append(self.budget.truncate_tool_result(raw, tc["name"], remaining=tool_result_budget))
        self._append_tool_messages(messages, text, tool_calls, results)
        return wd.record_round(tool_calls, results)

    async def _stream_agent_loop(self, messages: list[dict]):
        """Run the streaming tool-calling loop, yielding structured UI events."""
        total_tool_calls, had_tool_calls, force_text, continuations = 0, False, False, 0
        all_output_parts: list[str] = []
        turn_usage = self.budget.session.new_turn()
        watchdog = TrajectoryWatchdog()
        ledger = self._active_ledger()
        self._last_watchdog, self._last_ledger = watchdog, ledger

        for _ in range(self.recursion_limit):
            content_parts: list[str] = []
            tool_calls: list[dict] = []
            iter_finish_reason = ""

            messages = self.budget.enforce_budget(messages)
            iter_messages = list(messages)
            iter_usage_data: dict | None = None
            iter_output_text_parts: list[str] = []

            if self.api_style == "anthropic":
                streamer = self._stream_anthropic(messages, force_text=force_text)
            elif self._is_ollama:
                streamer = self._stream_ollama(messages, force_text=force_text)
            else:
                streamer = self._stream_openai(messages, force_text=force_text)

            try:
                async for event in streamer:
                    etype = event["type"]
                    if etype == "content_delta":
                        yield {"type": "token", "content": event["text"]}
                        content_parts.append(event["text"])
                        iter_output_text_parts.append(event["text"])
                    elif etype == "reasoning_delta":
                        yield {"type": "reasoning", "content": event["text"]}
                        iter_output_text_parts.append(event["text"])
                    elif etype == "usage":
                        iter_usage_data = event["usage"]
                    elif etype == "tool_call":
                        tool_calls.append(event)
                    elif etype == "finish":
                        iter_finish_reason = str(event.get("reason") or "")
            except Exception as exc:
                if not (self._is_ollama and self._is_oom_error(exc)):
                    raise
                self.budget.finalize_turn(turn_usage, total_tool_calls)
                lowered = self._lower_ollama_ctx()
                if lowered:
                    old, new = lowered
                    yield {
                        "type": "memory_limit",
                        "old_ctx": old,
                        "new_ctx": new,
                        "message": (
                            f"GPU ran out of memory at a {old:,}-token context "
                            f"window. Lowered to {new:,}."
                        ),
                    }
                else:
                    yield {
                        "type": "error",
                        "message": (
                            f"GPU out of memory even at the minimum context "
                            f"window ({self._ollama_num_ctx:,} tokens). Free GPU "
                            f"memory or switch to a smaller model."
                        ),
                    }
                return

            if tool_calls and iter_usage_data is None:
                for tc in tool_calls:
                    iter_output_text_parts.append(f"{tc.get('name', '')}({tc.get('args', {})})")

            self.budget.record_iteration(
                turn_usage,
                iter_messages,
                iter_usage_data,
                "".join(iter_output_text_parts),
                self.api_style,
            )

            if not tool_calls:
                if not content_parts and had_tool_calls and not force_text:
                    force_text = True
                    if all_output_parts and _is_response_incomplete("".join(all_output_parts), iter_finish_reason):
                        self._queue_continuation(messages, "", after_tool=True)
                    continue
                all_output_parts.extend(content_parts)
                combined_stream_text = "".join(all_output_parts)
                if continuations < 3 and _is_response_incomplete(combined_stream_text, iter_finish_reason):
                    continuations += 1
                    force_text = True
                    self._queue_continuation(messages, "".join(content_parts))
                    continue
                break

            force_text = False
            had_tool_calls = True

            text = "".join(content_parts)
            total_tool_calls += len(tool_calls)

            remaining = self.budget.remaining_context(messages)
            tool_result_budget = self._tool_result_budget(messages, len(tool_calls))
            if tool_result_budget is None:
                if not all_output_parts and content_parts:
                    all_output_parts.extend(content_parts)
                logger.warning(
                    "Context nearly exhausted (%d tokens remaining); "
                    "skipping tool dispatch for this turn to avoid hard limit.",
                    remaining,
                )
                yield {
                    "type": "notice",
                    "message": (
                        "Context window nearly full - ending turn early to "
                        "protect the response quality."
                    ),
                }
                break

            results: list[str] = []
            with bind_inspection_ledger(ledger):
                for tc in tool_calls:
                    yield {"type": "thought", "tool": tc["name"], "message": _humanize_tool_call(tc["name"], tc["args"])}
                    dup = watchdog.check_call(tc["name"], tc["args"])
                    result = dup if dup is not None else dispatch_tool(tc["name"], tc["args"], self.vector_store, self.graph)
                    result = self.budget.truncate_tool_result(result, tc["name"], remaining=tool_result_budget)
                    yield {"type": "tool_end", "tool": tc["name"]}
                    results.append(result)
            self._append_tool_messages(messages, text, tool_calls, results)
            if watchdog.record_round(tool_calls, results):
                force_text = True
                yield {"type": "notice", "message": "Loop guard: 3 consecutive tool rounds added no new evidence — synthesizing answer."}

            if self.budget.remaining_context(messages) < 0:
                if not all_output_parts and content_parts:
                    all_output_parts.extend(content_parts)
                logger.warning("Context window exhausted after tool dispatch; ending stream turn early.")
                yield {
                    "type": "notice",
                    "message": (
                        "Context window exhausted — ending turn early. "
                        "Start a new query to continue."
                    ),
                }
                break

        final_text = "".join(all_output_parts)
        normalized = self.output_normalizer.normalize(final_text)
        yield {"type": "normalized", "content": normalized}

        self.budget.finalize_turn(turn_usage, total_tool_calls)
        yield {"type": "usage", "turn": turn_usage, "session": self.budget.session}

        note = self._autotune_ollama_after_turn()
        if note:
            yield {"type": "notice", "message": note}

        report, gov_notice = self._evaluate_governance(normalized)
        if report is not None:
            yield {"type": "quality", "report": report}
        if gov_notice:
            yield {"type": "notice", "message": gov_notice}
        yield {"type": "done"}

    def ask(self, query: str, chat_history: list | None = None) -> str:
        """Run the agent loop synchronously and return the normalized response text."""
        messages = self._build_messages(query, chat_history)
        messages, budget_warn = self._preflight_budget(messages)
        if budget_warn:
            logger.warning("Preflight budget warning: %s", budget_warn)

        async def _run():
            try:
                text, _usage = await self._run_agent_loop(messages)
                return text
            finally:
                await self._aclose_loop_client()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import nest_asyncio

            nest_asyncio.apply()
            return loop.run_until_complete(_run())
        return asyncio.run(_run())

    async def astream(self, query: str, chat_history: list | None = None):
        """Async streaming generator yielding UI events for a query."""
        messages = self._build_messages(query, chat_history)
        messages, budget_warn = self._preflight_budget(messages)
        if budget_warn:
            yield {"type": "notice", "message": budget_warn}
        async for event in self._stream_agent_loop(messages):
            yield event

    def stream(self, query: str, chat_history: list | None = None) -> Generator[dict, None, None]:
        """Synchronous streaming wrapper over :meth:`astream` using a background thread."""
        sentinel = object()
        event_queue: queue.Queue = queue.Queue()

        async def _producer():
            try:
                async for event in self.astream(query, chat_history):
                    event_queue.put(event)
            except Exception as exc:
                event_queue.put({"type": "error", "message": describe_exception(exc)})
            finally:
                await self._aclose_loop_client()
                event_queue.put(sentinel)

        thread = threading.Thread(target=lambda: asyncio.run(_producer()), daemon=True)
        thread.start()

        while True:
            item = event_queue.get()
            if item is sentinel:
                break
            yield item

        thread.join()
