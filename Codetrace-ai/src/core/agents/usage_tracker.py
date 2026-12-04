"""Token counting helpers and per-turn / session token usage accumulators."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

def _get_litellm():
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
    import litellm

    litellm.suppress_debug_info = True
    return litellm


def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """Count tokens in a string using litellm, falling back to word count."""
    if not text:
        return 0
    try:
        return _get_litellm().token_counter(model=model_name, text=text)
    except Exception:
        return max(1, int(len(text.split()) * 1.3))


def _msg_has_tool_calls(msg: dict) -> bool:
    """True if this assistant message issues OpenAI tool_calls or Anthropic tool_use blocks."""
    if msg.get("role") != "assistant":
        return False
    if msg.get("tool_calls"):
        return True
    content = msg.get("content")
    if isinstance(content, list):
        return any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
    return False


def count_messages_tokens(messages: list[dict], model_name: str = "gpt-4o") -> int:
    """Estimate total tokens for a messages list using litellm."""
    try:
        return _get_litellm().token_counter(model=model_name, messages=messages)
    except Exception:
        total = 0
        for msg in messages:
            total += 4
            content = msg.get("content", "")
            if isinstance(content, str):
                total += count_tokens(content, model_name)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        total += count_tokens(block.get("text", "") or block.get("content", ""), model_name)
                    elif isinstance(block, str):
                        total += count_tokens(block, model_name)
        return total


@dataclass
class TurnUsage:
    """Token counts for a single agent turn (one user query)."""

    iter_input_tokens: list[int] = field(default_factory=list)
    iter_output_tokens: list[int] = field(default_factory=list)
    iter_cache_read_tokens: list[int] = field(default_factory=list)
    iter_cache_write_tokens: list[int] = field(default_factory=list)
    tool_calls: int = 0

    def add_iteration(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        """Append one iteration's billed input/output to this turn."""
        self.iter_input_tokens.append(int(input_tokens or 0))
        self.iter_output_tokens.append(int(output_tokens or 0))
        self.iter_cache_read_tokens.append(int(cache_read_tokens or 0))
        self.iter_cache_write_tokens.append(int(cache_write_tokens or 0))

    @property
    def total_input(self) -> int:
        return sum(self.iter_input_tokens)

    @property
    def total_output(self) -> int:
        return sum(self.iter_output_tokens)

    @property
    def total_cache_read(self) -> int:
        """Prompt tokens served from cache (a subset of total_input)."""
        return sum(self.iter_cache_read_tokens)

    @property
    def total_cache_write(self) -> int:
        """Prompt tokens written to cache (also a subset of total_input)."""
        return sum(self.iter_cache_write_tokens)

    @property
    def total_tokens(self) -> int:
        return self.total_input + self.total_output

    def format(self) -> str:
        """Return a compact display string for the CLI token counter."""
        cached = self.total_cache_read
        return (
            f"[dim]Tokens: [cyan]{self.total_input:,}[/cyan] in"
            + (f" ([blue]{cached:,}[/blue] cached)" if cached else "")
            + f" · [green]{self.total_output:,}[/green] out · "
            f"[yellow]{self.total_tokens:,}[/yellow] total"
            + (f" · [magenta]{self.tool_calls}[/magenta] tool call(s)" if self.tool_calls else "")
            + "[/dim]"
        )


@dataclass
class SessionUsage:
    """Aggregate token usage for the current chat session."""

    turns: List[TurnUsage] = field(default_factory=list)

    def record(self, turn: TurnUsage) -> None:
        self.turns.append(turn)

    def new_turn(self) -> TurnUsage:
        """Make a fresh TurnUsage for a new user query and record it right away."""
        turn = TurnUsage()
        self.turns.append(turn)
        return turn

    @property
    def total_input(self) -> int:
        return sum(t.total_input for t in self.turns)

    @property
    def total_output(self) -> int:
        return sum(t.total_output for t in self.turns)

    @property
    def total_cache_read(self) -> int:
        return sum(t.total_cache_read for t in self.turns)

    @property
    def total_tokens(self) -> int:
        return self.total_input + self.total_output
