"""Per-turn Trajectory Loop & No-Progress Watchdog for AgentOrchestrator."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_EVIDENCE_TOKEN_RE = re.compile(r"[\w./\\-]+\.[A-Za-z0-9_]+(?::[A-Za-z0-9_]+)?")


@dataclass
class TrajectoryWatchdog:
    """Detects duplicate tool calls and consecutive rounds with zero new evidence."""

    max_stagnant_rounds: int = 3
    seen_calls: set[tuple] = field(default_factory=set)
    seen_evidence: set[str] = field(default_factory=set)
    stagnant_rounds: int = 0
    duplicate_blocks: int = 0
    stagnation_stops: int = 0

    @staticmethod
    def _norm_path(raw: str) -> str:
        val = (raw or "").strip().replace("\\", "/")
        if not val:
            return ""
        return Path(val).as_posix().lstrip("./").lower()

    @classmethod
    def fingerprint_call(cls, tool_name: str, tool_args: dict) -> tuple:
        """Return a canonical hashable tuple representing a tool invocation."""
        args = tool_args if isinstance(tool_args, dict) else {}
        name = (tool_name or "").strip()

        if name == "read_file":
            return (
                name,
                cls._norm_path(str(args.get("file_path", ""))),
                int(args.get("start_line", 1) or 1),
                int(args.get("max_lines", 400) or 400),
            )
        if name == "write_file":
            content = str(args.get("content", ""))
            digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
            return (name, cls._norm_path(str(args.get("file_path", ""))), digest)
        if name in {"search_codebase", "git_diff"}:
            key = "query" if name == "search_codebase" else "target"
            return (name, " ".join(str(args.get(key, "")).split()).lower())
        if name == "inspect_index":
            return (
                name,
                " ".join(str(args.get("query", "")).split()).lower(),
                int(args.get("limit", 50) or 50),
            )
        if name in {"get_symbol_relations", "analyze_impact"}:
            return (name, str(args.get("symbol_id", "")).strip())
        if name == "grep_codebase":
            return (
                name,
                str(args.get("pattern", "")).strip(),
                cls._norm_path(str(args.get("path_filter", ""))),
                bool(args.get("is_regex", False)),
                bool(args.get("case_sensitive", True)),
            )
        items = tuple(sorted((str(k), repr(v)) for k, v in args.items()))
        return (name, items)

    def check_call(self, tool_name: str, tool_args: dict) -> Optional[str]:
        """Block exact duplicate tool invocations within the same turn."""
        fp = self.fingerprint_call(tool_name, tool_args)
        if fp in self.seen_calls:
            self.duplicate_blocks += 1
            return (
                f"[LOOP_GUARD] Duplicate '{tool_name}' call skipped — identical arguments "
                "were already executed in this turn. Use the result already in context "
                "or proceed to Phase 2 synthesis."
            )
        self.seen_calls.add(fp)
        return None

    def record_round(self, tool_calls: list[dict], results: list[str]) -> bool:
        """
        Update evidence coverage after a tool round.

        Returns True when ``max_stagnant_rounds`` consecutive rounds yield zero new
        evidence, signaling the loop to switch to ``force_text=True``.
        """
        new_evidence: set[str] = set()
        for res in results:
            text = str(res or "")
            if text.startswith("[LOOP_GUARD]"):
                continue
            if text.startswith(("Proposed:", "UNVERIFIED_EDIT:", "Blocked:")):
                digest = "write_fb:" + hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:12]
                new_evidence.add(digest)
            for m in _EVIDENCE_TOKEN_RE.finditer(text):
                new_evidence.add(m.group(0).replace("\\", "/").lower())

        fresh = new_evidence - self.seen_evidence
        if fresh:
            self.seen_evidence |= fresh
            self.stagnant_rounds = 0
            return False

        self.stagnant_rounds += 1
        if self.stagnant_rounds >= self.max_stagnant_rounds:
            self.stagnation_stops += 1
            return True
        return False

    @property
    def total_interventions(self) -> int:
        return self.duplicate_blocks + self.stagnation_stops
