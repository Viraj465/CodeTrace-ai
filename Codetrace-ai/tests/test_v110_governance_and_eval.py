"""Tests for v1.1.0 Verify-Before-Write gate, Trajectory Watchdog, and codetrace eval."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from typer.testing import CliRunner

import codetrace_mcp.server as mcp_server
from src.cli.diff_viewer import build_review_payload, render_diff_review_html
from src.cli.main import app as cli_app
from src.core.agents.output_normalizer import OutputNormalizer
from src.core.agents.retriever import AgentOrchestrator
from src.core.agents.token_manager import TokenBudgetManager
from src.core.agents.tools import (
    clear_pending_writes,
    dispatch_tool,
    propose_write_impl,
    write_file_impl,
)
from src.core.agents.trajectory_watchdog import TrajectoryWatchdog
from src.core.agents.verify_gate import (
    InspectionLedger,
    bind_inspection_ledger,
    compute_file_risk,
)
from src.core.database.sync_manager import SyncManager
from src.core.eval_runner import (
    EvalTask,
    generate_auto_eval_suite,
    load_eval_suite,
    run_eval_suite,
    score_eval_response,
)
from src.core.graph.orchestrator import GraphOrchestrator
from src.core.index_sync import index_project_directory


def _setup_two_file_repo(tmp_path: Path):
    proj = tmp_path / "proj"
    pkg = proj / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    core_py = pkg / "core.py"
    api_py = pkg / "api.py"
    core_py.write_text("def calc(x):\n    return x + 1\n", encoding="utf-8")
    api_py.write_text("from pkg.core import calc\n\ndef handle(v):\n    return calc(v)\n", encoding="utf-8")

    db_dir = proj / ".codetrace"
    sync = SyncManager(db_dir=str(db_dir))
    orch = GraphOrchestrator()
    orch.graph.db_path = db_dir / "graph_metadata.db"
    orch.graph._init_db()
    fake_vs = MagicMock()
    index_project_directory(proj, sync, orch, fake_vs)
    return proj, sync, orch.graph, fake_vs


def test_verify_gate_blocks_syntax_errors_and_broken_relative_imports(tmp_path, monkeypatch):
    proj = tmp_path / "repo"
    pkg = proj / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    monkeypatch.chdir(proj)
    clear_pending_writes()

    try:
        # 1. Invalid Python syntax is rejected in both direct and proposed writes.
        bad_syntax = "def broken(x\n    return x + 1\n"
        assert "UNVERIFIED_EDIT: Syntax error" in propose_write_impl("pkg/mod.py", bad_syntax)
        assert "UNVERIFIED_EDIT: Syntax error" in write_file_impl("pkg/mod.py", bad_syntax, project_root=str(proj), sync_index=False)

        # 2. Missing relative import is blocked, unless resolved on disk or in staged writes.
        bad_import = "from .does_not_exist import foo\n\ndef run():\n    return foo()\n"
        assert "UNVERIFIED_EDIT: Unresolved relative import" in propose_write_impl("pkg/mod.py", bad_import)

        ok_disk_import = "from .helper import helper\n\ndef run():\n    return helper()\n"
        assert propose_write_impl("pkg/mod.py", ok_disk_import).startswith("Proposed:")

        # Relative import targeting a sibling file that is only staged (not yet on disk) is allowed.
        assert propose_write_impl("pkg/new_sibling.py", "VAL = 42\n").startswith("Proposed:")
        ok_staged_import = "from .new_sibling import VAL\n\ndef get_val():\n    return VAL\n"
        assert propose_write_impl("pkg/mod2.py", ok_staged_import).startswith("Proposed:")
    finally:
        clear_pending_writes()


def test_inspection_ledger_enforces_read_and_blast_radius_before_write(tmp_path, monkeypatch):
    proj, _sync, graph, fake_vs = _setup_two_file_repo(tmp_path)
    monkeypatch.chdir(proj)
    clear_pending_writes()

    ledger = InspectionLedger()
    new_core = "def calc(x):\n    return x + 2\n"
    try:
        with bind_inspection_ledger(ledger):
            # Step 1: Must read existing file first.
            err1 = dispatch_tool("write_file", {"file_path": "pkg/core.py", "content": new_core}, fake_vs, graph)
            assert "UNVERIFIED_EDIT: Cannot modify existing file" in err1

            # Step 2: Reading core.py satisfies read check, but downstream api.py requires impact inspection.
            read_out = dispatch_tool("read_file", {"file_path": "pkg/core.py"}, fake_vs, graph)
            assert "def calc" in read_out
            err2 = dispatch_tool("write_file", {"file_path": "pkg/core.py", "content": new_core}, fake_vs, graph)
            assert "UNVERIFIED_EDIT:" in err2 and "api.py" in err2

            # Step 3: Running analyze_impact unlocks write_file.
            imp_out = dispatch_tool("analyze_impact", {"symbol_id": "pkg/core.py:calc"}, fake_vs, graph)
            assert "handle" in imp_out
            ok = dispatch_tool("write_file", {"file_path": "pkg/core.py", "content": new_core}, fake_vs, graph)
            assert ok.startswith("Proposed:")
            assert ledger.blocked_writes == 2
            assert ledger.verified_writes == 1
    finally:
        clear_pending_writes()


def test_mcp_verify_edit_grep_and_diff_risk_badge(tmp_path, monkeypatch):
    proj, _sync, graph, fake_vs = _setup_two_file_repo(tmp_path)
    monkeypatch.chdir(proj)
    monkeypatch.setattr(mcp_server, "graph", graph)
    monkeypatch.setattr(mcp_server, "vector_store", fake_vs)
    mcp_server.mcp_ledger = InspectionLedger()

    # grep_codebase tool works on MCP server.
    grep_res = mcp_server.grep_codebase("def calc")
    assert "pkg/core.py" in grep_res

    # verify_edit blocks syntax errors and uninspected writes, then passes after read + analyze_impact.
    assert "UNVERIFIED_EDIT: Syntax error" in mcp_server.verify_edit("pkg/core.py", "def calc(:\n")
    assert "UNVERIFIED_EDIT: Cannot modify" in mcp_server.verify_edit("pkg/core.py", "def calc(x):\n    return x * 2\n")

    mcp_server.read_file("pkg/core.py")
    assert "UNVERIFIED_EDIT:" in mcp_server.verify_edit("pkg/core.py", "def calc(x):\n    return x * 2\n")
    mcp_server.analyze_impact("pkg/core.py:calc")
    verified = mcp_server.verify_edit("pkg/core.py", "def calc(x):\n    return x * 2\n")
    assert verified.startswith("VERIFIED_EDIT:") and "risk=" in verified

    # Risk calculation + Diff Studio HTML badge rendering.
    high_risk = compute_file_risk("src/core/auth.py", False, [{"file": "a.py", "symbols": 2}])
    assert high_risk["level"] == "high"
    payload = build_review_payload(
        [{"file_path": str(proj / "pkg/core.py"), "content": "def calc(x):\n    return x * 2\n", "diff": [], "is_new_file": False}],
        project_root=proj,
        graph=graph,
    )
    assert payload["files"][0]["risk"]["level"] == "medium"
    html = render_diff_review_html(payload, csrf_token="tok")
    assert "risk-pill" in html and "RISK:" in html


async def test_trajectory_watchdog_blocks_duplicates_and_stops_stagnant_loops(monkeypatch):
    wd = TrajectoryWatchdog(max_stagnant_rounds=2)
    assert wd.check_call("read_file", {"file_path": "./src/app.py", "start_line": 1, "max_lines": 100}) is None
    # Different page is allowed; identical page is blocked.
    assert wd.check_call("read_file", {"file_path": "src/app.py", "start_line": 101, "max_lines": 100}) is None
    dup_msg = wd.check_call("read_file", {"file_path": "src/app.py", "start_line": 1, "max_lines": 100})
    assert dup_msg is not None and dup_msg.startswith("[LOOP_GUARD]")

    # Streaming loop integration: 3 rounds with zero new evidence triggers loop guard and force_text=True.
    orch = object.__new__(AgentOrchestrator)
    orch._is_ollama = False
    orch.api_style = "openai"
    orch.recursion_limit = 8
    orch.budget = TokenBudgetManager(model_name="gpt-4o-mini")
    orch.output_normalizer = OutputNormalizer(tier="tier2")
    orch.vector_store = object()
    orch.graph = object()
    orch._session_ledger = InspectionLedger()

    monkeypatch.setattr("src.core.agents.retriever.dispatch_tool", lambda *a, **kw: "No matches found.")

    force_flags: list[bool] = []
    round_num = 0

    async def fake_stream(_messages, force_text=False):
        nonlocal round_num
        round_num += 1
        force_flags.append(force_text)
        if not force_text:
            yield {"type": "tool_call", "id": f"tc{round_num}", "name": "grep_codebase", "args": {"pattern": f"miss_{round_num}"}}
            yield {"type": "finish", "reason": "stop"}
        else:
            yield {"type": "content_delta", "text": "Insufficient context after bounded search."}
            yield {"type": "finish", "reason": "stop"}

    orch._stream_openai = fake_stream
    events = [ev async for ev in orch._stream_agent_loop([{"role": "user", "content": "Find missing"}])]
    assert force_flags == [False, False, False, True]
    assert any(ev.get("type") == "notice" and "Loop guard" in ev.get("message", "") for ev in events)
    assert orch._last_watchdog.stagnation_stops == 1


def test_eval_runner_and_cli_eval_command(tmp_path, monkeypatch):
    proj, sync, graph, fake_vs = _setup_two_file_repo(tmp_path)

    # 1. Auto-generated suite includes blast_radius, citation, and abstention tasks.
    auto_tasks = generate_auto_eval_suite(graph, sync, proj, limit=3)
    categories = [t.category for t in auto_tasks]
    assert "blast_radius" in categories
    assert "abstention" in categories

    # 2. YAML & JSON suite loading.
    yaml_suite = tmp_path / "suite.yaml"
    yaml_suite.write_text(
        "tasks:\n  - id: t1\n    category: citation\n    prompt: Check core\n    expected_files: [pkg/core.py]\n",
        encoding="utf-8",
    )
    loaded = load_eval_suite(yaml_suite)
    assert len(loaded) == 1 and loaded[0].expected_files == ["pkg/core.py"]

    # 3. Deterministic scoring rejects fabricated citations and passes verified abstention.
    bad_cite = score_eval_response(loaded[0], "See `pkg/missing.py:1`.", sync, proj)
    assert not bad_cite.passed and bad_cite.citation_precision == 0.0

    good_cite = score_eval_response(loaded[0], "Confirmed in `pkg/core.py:1`.", sync, proj)
    assert good_cite.passed and good_cite.citation_precision == 1.0

    abstain_task = EvalTask(id="abs", category="abstention", prompt="Missing?", must_abstain=True)
    assert score_eval_response(abstain_task, "UNRESOLVED: That isn't indexed.", sync, proj).passed
    assert not score_eval_response(abstain_task, "It is in `ghost.py:12`.", sync, proj).passed

    # 4. Full `codetrace eval` CLI smoke test with mocked orchestrator & store.
    home = tmp_path / "home"
    cfg_dir = home / ".codetrace"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text(json.dumps({"provider": "openai", "api_key": "sk-test", "model_name": "gpt-4o"}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr("src.backend.vector_store.VectorStore", lambda config=None: fake_vs)

    class _FakeAgent:
        provider = "openai"
        model = "gpt-4o"
        budget = TokenBudgetManager(model_name="gpt-4o")
        _session_ledger = InspectionLedger()
        _last_ledger = _session_ledger
        _last_watchdog = TrajectoryWatchdog()

        def ask(self, prompt: str) -> str:
            t = self.budget.session.new_turn()
            t.iter_input_tokens.append(100)
            t.iter_output_tokens.append(25)
            self.budget.finalize_turn(t, 1)
            if "ghost_unindexed_9f3a.py" in prompt:
                return "UNRESOLVED: That isn't indexed."
            return "CONFIRMED in `pkg/core.py:1` and callers in `pkg/api.py:3`."

    monkeypatch.setattr("src.core.agents.retriever.AgentOrchestrator", lambda vs, g: _FakeAgent())

    out_report = tmp_path / "report.json"
    runner = CliRunner()
    res = runner.invoke(cli_app, ["eval", str(proj), "--limit", "2", "--output", str(out_report)])
    assert res.exit_code == 0, res.output
    assert "CodeTrace Structural Eval Results" in res.output
    report = json.loads(out_report.read_text(encoding="utf-8"))
    assert report["total_tasks"] == 2
    assert report["passed_tasks"] == 2
    assert report["abstention_accuracy"] == 1.0


async def test_anthropic_respects_force_text_and_valid_tool_choice():
    orch = object.__new__(AgentOrchestrator)
    orch.provider = "anthropic"
    orch.api_style = "anthropic"
    orch.model = "claude-sonnet-5"
    orch._temperature = 0.3
    orch.anthropic_tool_schemas = [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}]
    orch.budget = TokenBudgetManager(model_name="claude-sonnet-5")

    captured: list[dict] = []

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"content": [{"type": "text", "text": "ok"}]}

    class _FakeClient:
        async def post(self, _url, json=None):
            captured.append(json)
            return _FakeResp()

    orch._client_instance = _FakeClient()
    orch._client_loop = None

    # Use asyncio.get_running_loop() matching client property
    import asyncio
    orch._client_loop = asyncio.get_running_loop()

    await orch._anthropic_completion([{"role": "user", "content": "hi"}], force_text=False)
    await orch._anthropic_completion([{"role": "user", "content": "hi"}], force_text=True)

    assert captured[0]["tools"] == orch.anthropic_tool_schemas
    assert captured[0]["tool_choice"] == {"type": "auto"}
    assert "tools" not in captured[1]
    assert "tool_choice" not in captured[1]
