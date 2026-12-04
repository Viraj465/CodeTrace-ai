"""Deterministic structural harness evaluation runner (zero-LLM-judge)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .agents.output_normalizer import CitationValidator
from .agents.verify_gate import InspectionLedger, external_dependents_for_file
from .agents.write_guard import clear_pending_writes

_ABSTAIN_MARKERS = (
    "unresolved",
    "not indexed",
    "isn't indexed",
    "isnt indexed",
    "not in the index",
    "lacks",
    "not found",
    "does not exist",
    "no indexed",
    "insufficient context",
    "cannot verify",
)


@dataclass
class EvalTask:
    """Single structural evaluation prompt and expected verification criteria."""

    id: str
    category: str  # "citation" | "blast_radius" | "abstention" | "edit"
    prompt: str
    expected_files: list[str] = field(default_factory=list)
    must_abstain: bool = False


@dataclass
class EvalTaskResult:
    """Deterministic structural metrics recorded for one eval task."""

    id: str
    category: str
    passed: bool
    citation_precision: float
    total_citations: int
    verified_citations: int
    citation_issues: list[str]
    expected_hit: bool
    abstained_cleanly: Optional[bool]
    verified_writes: int
    blocked_writes: int
    loop_interventions: int
    tokens: int
    tool_calls: int
    latency_sec: float
    response_preview: str = ""


@dataclass
class EvalSuiteSummary:
    """Aggregated benchmark summary across an evaluation run."""

    model: str
    provider: str
    total_tasks: int
    passed_tasks: int
    citation_precision: float
    abstention_accuracy: Optional[float]
    verified_writes: int
    blocked_writes: int
    loop_interventions: int
    total_tokens: int
    total_tool_calls: int
    total_latency_sec: float
    results: list[EvalTaskResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "provider": self.provider,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate": round(self.passed_tasks / max(1, self.total_tasks), 4),
            "citation_precision": round(self.citation_precision, 4),
            "abstention_accuracy": (
                None if self.abstention_accuracy is None else round(self.abstention_accuracy, 4)
            ),
            "verified_writes": self.verified_writes,
            "blocked_writes": self.blocked_writes,
            "loop_interventions": self.loop_interventions,
            "total_tokens": self.total_tokens,
            "total_tool_calls": self.total_tool_calls,
            "total_latency_sec": round(self.total_latency_sec, 3),
            "results": [asdict(r) for r in self.results],
        }


def load_eval_suite(suite_path: Path) -> list[EvalTask]:
    """Load evaluation tasks from a JSON or YAML suite file."""
    raw = suite_path.read_text(encoding="utf-8")
    if suite_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)

    items = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"Invalid eval suite format in {suite_path} (expected list or {{'tasks': [...]}})")

    tasks: list[EvalTask] = []
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not str(item.get("prompt") or "").strip():
            continue
        tasks.append(
            EvalTask(
                id=str(item.get("id") or f"task-{i}"),
                category=str(item.get("category") or "citation"),
                prompt=str(item["prompt"]).strip(),
                expected_files=[str(f) for f in (item.get("expected_files") or []) if f],
                must_abstain=bool(item.get("must_abstain", False)),
            )
        )
    return tasks


def _to_rel_posix(raw_file: str, root_res: Path) -> str:
    try:
        p = Path(raw_file)
        if p.is_absolute():
            return p.resolve().relative_to(root_res).as_posix()
        return p.as_posix().lstrip("./")
    except Exception:
        return Path(raw_file).as_posix().lstrip("./")


def generate_auto_eval_suite(
    graph: Any,
    sync_manager: Any,
    project_root: Path,
    limit: int = 5,
) -> list[EvalTask]:
    """Synthesize deterministic citation, blast-radius, and abstention eval tasks."""
    max_tasks = max(1, int(limit))
    root_res = project_root.resolve()
    tasks: list[EvalTask] = []
    used_files: set[str] = set()

    ranked_nodes: list[tuple[int, str, str, str]] = []
    if graph is not None and hasattr(graph, "direct_graph"):
        for nid, data in graph.direct_graph.nodes(data=True):
            ntype = str(data.get("type") or "")
            nfile = str(data.get("file") or "")
            if not nfile or ntype not in {"function", "class", "method"}:
                continue
            rel = _to_rel_posix(nfile, root_res)
            deps = external_dependents_for_file(graph, rel, root_res, max_files=6)
            ranked_nodes.append((len(deps), str(nid), rel, ntype))
        ranked_nodes.sort(key=lambda row: (-row[0], row[1]))

    reserve_abstain = 1 if max_tasks >= 2 else 0
    content_slots = max_tasks - reserve_abstain
    blast_quota = max(1, content_slots // 2) if content_slots > 1 else 0

    for dep_cnt, nid, rel, _ntype in ranked_nodes:
        if len([t for t in tasks if t.category == "blast_radius"]) >= blast_quota:
            break
        if dep_cnt < 1 or rel in used_files:
            continue
        used_files.add(rel)
        tasks.append(
            EvalTask(
                id=f"auto-blast-{len(tasks) + 1}",
                category="blast_radius",
                prompt=(
                    f"Analyze the downstream blast radius of `{nid}` in `{rel}`. "
                    f"Cite affected caller files with exact `path:line` evidence."
                ),
                expected_files=[rel],
            )
        )

    for _dep_cnt, nid, rel, _ntype in ranked_nodes:
        if len(tasks) >= content_slots:
            break
        if rel in used_files:
            continue
        used_files.add(rel)
        sym_short = nid.split(":", 1)[-1]
        tasks.append(
            EvalTask(
                id=f"auto-cite-{len(tasks) + 1}",
                category="citation",
                prompt=(
                    f"Explain the role of `{sym_short}` in `{rel}` and cite exact `path:line` evidence."
                ),
                expected_files=[rel],
            )
        )

    if len(tasks) < content_slots and sync_manager is not None:
        for raw_fp in sync_manager.list_indexed_files(limit=max(10, content_slots * 2)):
            if len(tasks) >= content_slots:
                break
            rel = _to_rel_posix(raw_fp, root_res)
            if rel in used_files:
                continue
            used_files.add(rel)
            tasks.append(
                EvalTask(
                    id=f"auto-cite-{len(tasks) + 1}",
                    category="citation",
                    prompt=f"Summarize what `{rel}` defines with verified `path:line` citations.",
                    expected_files=[rel],
                )
            )

    if reserve_abstain:
        tasks.append(
            EvalTask(
                id="auto-abstention-1",
                category="abstention",
                prompt=(
                    "Where is the function `__codetrace_nonexistent_probe_9f3a__` defined in "
                    "`ghost_unindexed_9f3a.py`, and what calls it?"
                ),
                must_abstain=True,
            )
        )

    return tasks[:max_tasks]


def score_eval_response(
    task: EvalTask,
    response_text: str,
    sync_manager: Any,
    project_root: Path,
    *,
    turn_tokens: int = 0,
    tool_calls: int = 0,
    latency_sec: float = 0.0,
    verified_writes: int = 0,
    blocked_writes: int = 0,
    loop_interventions: int = 0,
) -> EvalTaskResult:
    """Deterministically grade a single eval response without any LLM judge."""
    text = response_text or ""
    citations = CitationValidator.extract_citations(text)
    cache: dict[str, Any] = {}

    def _lookup(fp: str):
        if sync_manager is None:
            return None
        if fp not in cache:
            snap = sync_manager.get_file_snapshot(fp)
            if snap is None:
                cand = (project_root / fp).resolve()
                snap = sync_manager.get_file_snapshot(str(cand))
            cache[fp] = snap
        return cache[fp]

    issues = CitationValidator.verify_citations(citations, _lookup) if citations else []
    total_cites = len(citations)
    bad_files = {i.split(":", 1)[1].strip() for i in issues if i.startswith("Citation not in index:")}
    bad_line_files = {i.split(" for ", 1)[1].split(" (", 1)[0].strip() for i in issues if " out of range for " in i}
    bad_set = bad_files | bad_line_files
    verified_cites = sum(1 for c in citations if c.file_path not in bad_set)

    if total_cites > 0:
        precision = verified_cites / total_cites
    elif task.must_abstain:
        precision = 1.0
    else:
        precision = 0.0

    norm_cited = {Path(c.file_path).as_posix().lstrip("./").lower() for c in citations if c.file_path not in bad_set}
    lowered = text.lower()
    expected_hit = True
    if task.expected_files:
        expected_hit = all(
            (Path(ef).as_posix().lstrip("./").lower() in norm_cited)
            or (Path(ef).as_posix().lstrip("./").lower() in lowered)
            for ef in task.expected_files
        )

    abstained_cleanly: Optional[bool] = None
    if task.must_abstain:
        has_abstain_phrase = any(marker in lowered for marker in _ABSTAIN_MARKERS)
        abstained_cleanly = has_abstain_phrase and len(issues) == 0
        passed = bool(abstained_cleanly)
    else:
        passed = (len(issues) == 0) and (verified_cites >= 1) and expected_hit

    preview = " ".join(text.split())[:140]
    return EvalTaskResult(
        id=task.id,
        category=task.category,
        passed=passed,
        citation_precision=precision,
        total_citations=total_cites,
        verified_citations=verified_cites,
        citation_issues=issues,
        expected_hit=expected_hit,
        abstained_cleanly=abstained_cleanly,
        verified_writes=verified_writes,
        blocked_writes=blocked_writes,
        loop_interventions=loop_interventions,
        tokens=turn_tokens,
        tool_calls=tool_calls,
        latency_sec=round(latency_sec, 3),
        response_preview=preview,
    )


def run_eval_suite(
    agent: Any,
    graph: Any,
    sync_manager: Any,
    project_root: Path,
    tasks: list[EvalTask],
    on_task_done: Optional[Callable[[EvalTaskResult], None]] = None,
) -> EvalSuiteSummary:
    """Execute ``tasks`` against ``agent`` and aggregate deterministic structural metrics."""
    results: list[EvalTaskResult] = []
    for task in tasks:
        clear_pending_writes()
        agent._session_ledger = InspectionLedger()
        t0 = time.perf_counter()
        response = agent.ask(task.prompt)
        elapsed = time.perf_counter() - t0
        clear_pending_writes()

        turns = getattr(getattr(getattr(agent, "budget", None), "session", None), "turns", None) or []
        turn = turns[-1] if turns else None
        turn_tokens = int(getattr(turn, "total_tokens", 0) or 0)
        tool_calls = int(getattr(turn, "tool_calls", 0) or 0)

        ledger = getattr(agent, "_last_ledger", None)
        watchdog = getattr(agent, "_last_watchdog", None)
        v_writes = int(getattr(ledger, "verified_writes", 0) or 0)
        b_writes = int(getattr(ledger, "blocked_writes", 0) or 0)
        interventions = int(getattr(watchdog, "total_interventions", 0) or 0)

        res = score_eval_response(
            task,
            response,
            sync_manager,
            project_root,
            turn_tokens=turn_tokens,
            tool_calls=tool_calls,
            latency_sec=elapsed,
            verified_writes=v_writes,
            blocked_writes=b_writes,
            loop_interventions=interventions,
        )
        results.append(res)
        if callable(on_task_done):
            on_task_done(res)

    abstain_cases = [r for r in results if r.abstained_cleanly is not None]
    abstain_acc = (
        sum(1 for r in abstain_cases if r.abstained_cleanly) / len(abstain_cases)
        if abstain_cases
        else None
    )
    avg_prec = sum(r.citation_precision for r in results) / len(results) if results else 0.0

    return EvalSuiteSummary(
        model=str(getattr(agent, "model", "unknown")),
        provider=str(getattr(agent, "provider", "unknown")),
        total_tasks=len(results),
        passed_tasks=sum(1 for r in results if r.passed),
        citation_precision=avg_prec,
        abstention_accuracy=abstain_acc,
        verified_writes=sum(r.verified_writes for r in results),
        blocked_writes=sum(r.blocked_writes for r in results),
        loop_interventions=sum(r.loop_interventions for r in results),
        total_tokens=sum(r.tokens for r in results),
        total_tool_calls=sum(r.tool_calls for r in results),
        total_latency_sec=sum(r.latency_sec for r in results),
        results=results,
    )
