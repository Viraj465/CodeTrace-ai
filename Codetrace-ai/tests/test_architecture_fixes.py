"""
Tests verifying the Two-Tier Background Index Sync and all architectural fixes (B1-B8).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

import codetrace_mcp.server as mcp_server
from src.backend.chat_store import ChatStore
from src.backend.vector_store import Document, VectorStore, VectorStoreConfig
from src.cli import config_helpers
from src.cli.main import app as cli_app
from src.core.agents.output_normalizer import OutputNormalizer
from src.core.agents.retriever import AgentOrchestrator
from src.core.agents.tools import (
    analyze_impact_impl,
    clear_pending_writes,
    get_symbol_relations_impl,
    propose_write_impl,
    read_file_impl,
    search_codebase_impl,
    write_file_impl,
)
from src.core.database.sync_manager import SyncManager
from src.core.graph.builder import CodeGraph
from src.core.graph.orchestrator import GraphOrchestrator
from src.core.index_sync import (
    flush_background_sync,
    index_project_directory,
    sync_written_files,
)

CODETRACE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = CODETRACE_ROOT.parent


# ---------------------------------------------------------------------------
# B1: Two-Tier Background Index Sync (Zero-Stall Foreground + Coalesced BG)
# ---------------------------------------------------------------------------


def test_b1_write_file_updates_snapshot_and_graph_immediately_and_syncs_vectors_in_bg(
    tmp_path, monkeypatch
):
    proj = tmp_path / "proj"
    proj.mkdir()
    a_py = proj / "a.py"
    b_py = proj / "b.py"
    a_py.write_text("def old_fn():\n    return 1\n", encoding="utf-8")
    b_py.write_text("from a import old_fn\n\ndef caller():\n    return old_fn()\n", encoding="utf-8")

    db_dir = proj / ".codetrace"
    sync = SyncManager(db_dir=str(db_dir))
    orch = GraphOrchestrator()
    orch.graph.db_path = db_dir / "graph_metadata.db"
    orch.graph._init_db()

    fake_vs = MagicMock()
    index_project_directory(proj, sync, orch, fake_vs)
    monkeypatch.chdir(proj)

    fake_vs.reset_mock()
    new_a = (
        "def old_fn():\n    return 42\n\n"
        "def new_fn():\n    return old_fn()\n"
    )
    t0 = time.perf_counter()
    res = write_file_impl(
        "a.py",
        new_a,
        project_root=str(proj),
        graph=orch.graph,
        vector_store=fake_vs,
        background_sync=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.startswith("Successfully wrote")
    # Foreground path must stay fast (no heavy embedding blocking caller)
    assert elapsed_ms < 2000.0

    # Tier 1: read_file_impl & CodeGraph reflect edit immediately
    snap_out = read_file_impl("a.py")
    assert "return 42" in snap_out

    rels = get_symbol_relations_impl(orch.graph, "a.py:old_fn")
    assert "b.py:caller" in rels      # inbound caller from unchanged file preserved
    assert "a.py:new_fn" in rels      # new intra-file call edge visible immediately

    # Tier 2: search_codebase_impl waits on background barrier so vectors are fresh
    fake_vs.hybrid_search.return_value = [
        Document(page_content="def new_fn(): ...", metadata={"file_path": str(a_py), "qualified_name": "new_fn", "type": "function"})
    ]
    search_out = search_codebase_impl(fake_vs, "new_fn")
    assert "new_fn" in search_out
    assert fake_vs.delete_by_file.called
    assert fake_vs.add_symbols_batch.called

    # Persisted SQLite graph_metadata.db must also have the delta after bg flush
    assert flush_background_sync(timeout=5.0)
    reloaded = CodeGraph(db_dir=db_dir)
    assert f"{a_py}:new_fn" in reloaded.get_callers(f"{a_py}:old_fn")
    assert f"{b_py}:caller" in reloaded.get_callers(f"{a_py}:old_fn")


def test_b1_batch_sync_resolves_cross_file_calls(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    db_dir = proj / ".codetrace"
    sync = SyncManager(db_dir=str(db_dir))
    orch = GraphOrchestrator()
    orch.graph.db_path = db_dir / "graph_metadata.db"
    orch.graph._init_db()

    a_py = proj / "a.py"
    b_py = proj / "b.py"
    a_py.write_text("def helper_x():\n    return 9\n", encoding="utf-8")
    b_py.write_text("def run():\n    return helper_x()\n", encoding="utf-8")

    sync_written_files([a_py, b_py], project_root=proj, graph=orch.graph, vector_store=None, background=False)
    assert f"{b_py}:run" in orch.graph.get_callers(f"{a_py}:helper_x")


# ---------------------------------------------------------------------------
# B2: CI Workflow & Dependency Alignment
# ---------------------------------------------------------------------------


def test_b2_ci_workflow_matches_pyproject_python_and_torch_floor():
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not ci_path.exists():
        pytest.skip("ci.yml not present outside package root")
    ci_text = ci_path.read_text(encoding="utf-8")
    assert '"3.10"' not in ci_text
    assert '"3.11"' in ci_text and '"3.12"' in ci_text
    assert "torch==2.5.1" not in ci_text
    assert "torch>=2.13.0" in ci_text


def test_b8_pyproject_drops_unused_pydantic():
    pyproj = (CODETRACE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "pydantic" not in pyproj


# ---------------------------------------------------------------------------
# B3: `codetrace init --llm` Never Leaves model_name Empty
# ---------------------------------------------------------------------------


def test_b3_setup_provider_from_flag_writes_valid_model_and_rejects_bad_provider(tmp_path, monkeypatch):
    from rich.console import Console
    import typer

    cfg_path = tmp_path / "config.json"
    con = Console(quiet=True)

    # Unsupported provider exits cleanly with non-zero exit
    with pytest.raises(typer.Exit):
        config_helpers.setup_provider_from_flag("nonexistent", "", cfg_path, con)

    # Ollama with --model writes full config (no empty model_name)
    config_helpers.setup_provider_from_flag("ollama", "qwen2.5-coder:7b", cfg_path, con, offline=True)
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["provider"] == "ollama"
    assert saved["model_name"] == "qwen2.5-coder:7b"
    assert saved["base_url"] == "http://localhost:11434/v1"

    # Cloud provider fills default model when --model omitted
    monkeypatch.setattr(config_helpers.Prompt, "ask", lambda *a, **kw: "sk-fake-123456")
    config_helpers.setup_provider_from_flag("openai", "", cfg_path, con, offline=False)
    saved_cloud = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved_cloud["provider"] == "openai"
    assert saved_cloud["model_name"] == config_helpers.DEFAULT_PROVIDER_MODELS["openai"]


# ---------------------------------------------------------------------------
# B4: FlashRank Offline Fallback & --fast Mode
# ---------------------------------------------------------------------------


def test_b4_rerank_falls_back_to_rrf_on_ranker_init_failure_and_respects_use_reranker(monkeypatch):
    vs = object.__new__(VectorStore)
    vs.config = VectorStoreConfig(use_reranker=True, top_k=2)
    vs._reranker = None

    docs = [
        Document(page_content="one", metadata={}),
        Document(page_content="two", metadata={}),
        Document(page_content="three", metadata={}),
    ]

    def fail_ranker(*a, **kw):
        raise OSError("HF_HUB_OFFLINE=1: model not cached")

    monkeypatch.setattr("src.backend.vector_store.Ranker", fail_ranker)
    out = vs._rerank("query", docs)
    assert [d.page_content for d in out] == ["one", "two"]

    # use_reranker=False (--fast) skips Ranker entirely
    vs.config = VectorStoreConfig(use_reranker=False, top_k=2)
    out_fast = vs._rerank("query", docs)
    assert [d.page_content for d in out_fast] == ["one", "two"]


# ---------------------------------------------------------------------------
# B5: Runtime Governance Notice, Constraints Enforcement & MCP Parity
# ---------------------------------------------------------------------------


def test_b5_retriever_governance_notice_and_constraints_manifest(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / ".codetrace").mkdir(parents=True)
    (proj / "src" / "auth").mkdir(parents=True)
    (proj / "src" / "cli").mkdir(parents=True)
    sync = SyncManager(db_dir=str(proj / ".codetrace"))
    sync.upsert_file_snapshot(str(proj / "src" / "app.py"), "x = 1\n", file_hash="h1")

    monkeypatch.chdir(proj)

    # Governance check inside AgentOrchestrator
    orch = object.__new__(AgentOrchestrator)
    orch.output_normalizer = OutputNormalizer(tier="tier2")

    clean_report, clean_notice = orch._evaluate_governance(
        "**CONFIRMED** — Defined at `src/app.py:1`."
    )
    assert clean_notice is None
    assert clean_report["evidence_label_ok"] is True
    assert clean_report["citation_issues"] == []

    bad_report, bad_notice = orch._evaluate_governance(
        "**CONFIRMED** — Missing cite here.\n"
        "**CONFIRMED** — Bad ref `src/ghost.py:99`."
    )
    assert bad_notice is not None and "Evidence check:" in bad_notice
    assert len(bad_report["evidence_label_issues"]) == 1
    assert any("src/ghost.py" in i for i in bad_report["citation_issues"])

    # .codetrace/constraints.yaml enforcement
    (proj / ".codetrace" / "constraints.yaml").write_text(
        """
read_only:
  - "src/auth/**"
forbidden_patterns:
  - pattern: "eval\\\\("
    message: "eval() is forbidden"
layer_rules:
  - from: "src/cli/**"
    forbid_imports:
      - "sqlite3"
    message: "CLI must not import sqlite3 directly"
""",
        encoding="utf-8",
    )

    clear_pending_writes()
    assert "read-only" in propose_write_impl("src/auth/login.py", "x = 1\n")
    assert "eval() is forbidden" in write_file_impl("src/cli/ok.py", "eval('1')\n", project_root=str(proj))
    assert "layer rule violation" in propose_write_impl("src/cli/ok.py", "import sqlite3\n")
    assert propose_write_impl("src/cli/ok.py", "x = 1\n").startswith("Proposed:")
    clear_pending_writes()


def test_b5_mcp_write_file_syncs_index_and_includes_blast_radius(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    a_py = proj / "a.py"
    b_py = proj / "b.py"
    a_py.write_text("def core():\n    return 1\n", encoding="utf-8")
    b_py.write_text("from a import core\n\ndef user():\n    return core()\n", encoding="utf-8")

    db_dir = proj / ".codetrace"
    sync = SyncManager(db_dir=str(db_dir))
    orch = GraphOrchestrator()
    orch.graph.db_path = db_dir / "graph_metadata.db"
    orch.graph._init_db()
    fake_vs = MagicMock()
    index_project_directory(proj, sync, orch, fake_vs)

    monkeypatch.chdir(proj)
    monkeypatch.setattr(mcp_server, "graph", orch.graph)
    monkeypatch.setattr(mcp_server, "vector_store", fake_vs)

    out = mcp_server.write_file("a.py", "def core():\n    return 2\n")
    assert out.startswith("Successfully wrote")
    assert "Blast radius" in out and "b.py" in out
    assert "return 2" in read_file_impl("a.py")
    assert flush_background_sync(timeout=5.0)


# ---------------------------------------------------------------------------
# B6: Ownership Edges (`defines`) Excluded From Callers & Blast Radius
# ---------------------------------------------------------------------------


def test_b6_ownership_edges_excluded_from_callers_and_shown_in_relations():
    orch = GraphOrchestrator()
    code = (
        "class Service:\n"
        "    def run(self):\n"
        "        return self.helper()\n"
        "    def helper(self):\n"
        "        return 1\n"
    )
    symbols, calls = orch.parser.extract_symbols_and_calls(code, "python")
    all_sym = [("app.py", s) for s in symbols]
    all_calls = [("app.py", c) for c in calls]
    nodes_b, edges_b = orch.build_batch(all_sym, all_calls)
    own_b = orch.build_ownership_batch(all_sym)

    orch.graph.add_nodes_batch(nodes_b)
    orch.graph.add_edges_batch(edges_b)
    orch.graph.add_ownership_batch(own_b)

    assert ("app.py:Service", "app.py:Service.run") in own_b
    assert ("app.py:Service", "app.py:Service.helper") in own_b
    # `Service` defines `Service.helper`, but does NOT call it:
    assert orch.graph.get_callers("app.py:Service.helper") == ["app.py:Service.run"]
    assert "Total affected symbols: 1" in analyze_impact_impl(orch.graph, "app.py:Service.helper")
    cls_rel = get_symbol_relations_impl(orch.graph, "app.py:Service")
    assert "Defines methods:" in cls_rel and "app.py:Service.run" in cls_rel


# ---------------------------------------------------------------------------
# B7 & B8: MCP Discovery, ChatStore WAL, History Search & Resume Latest
# ---------------------------------------------------------------------------


def test_b7_discover_mcp_servers_handles_vscode_servers_key(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".vscode").mkdir(parents=True)
    (home / ".cursor").mkdir(parents=True)
    (home / ".vscode" / "mcp.json").write_text(
        json.dumps({"servers": {"vs_srv": {"type": "stdio", "command": "node"}}}),
        encoding="utf-8",
    )
    (home / ".cursor" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"cur_srv": {"command": "python"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    found = config_helpers.discover_mcp_servers()
    assert set(found) == {"vs_srv", "cur_srv"}
    assert "type" not in found["vs_srv"]


def test_b8_chat_store_wal_and_history_search_cli(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    db_dir = proj / ".codetrace"
    db_dir.mkdir(parents=True)

    store = ChatStore(db_dir / "chat_history.db")
    try:
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        sid = store.create_session(str(proj))
        store.add_message(sid, "user", "find authentication middleware bug")
        assert store.get_latest_session_id() == sid
    finally:
        store.close()

    monkeypatch.chdir(proj)
    res = CliRunner().invoke(cli_app, ["history", "--search", "middleware"])
    assert res.exit_code == 0
    assert sid in res.output


async def test_output_depth_preflight_citation_and_stream_usage_fixes():
    from src.core.agents.output_normalizer import CitationValidator, OutputNormalizer
    from src.core.agents.prompts import SYSTEM_PROMPT
    from src.core.agents.token_manager import TokenBudgetManager

    # 1. System prompt no longer enforces ultra-terse 1-line responses or discourages tool calls
    assert "**Tone:** Terse" not in SYSTEM_PROMPT
    assert "Tool calls cost latency and money" not in SYSTEM_PROMPT
    assert "File-by-File & Component Breakdown" in SYSTEM_PROMPT

    # 2. Preflight extracts folder/subsystem names without slashes (e.g. 'interp')
    orch = object.__new__(AgentOrchestrator)
    queries = orch._extract_index_queries("explain me the interp folder and what it does")
    assert "interp" in queries

    # 3. Dotted Python attributes like `language_model.layers` are not false-positive file citations
    cites = CitationValidator.extract_citations(
        "Adapters target `language_model.layers` in `src/hackrl/train/sft.py:42` and `config.py`."
    )
    assert [(c.file_path, c.line_number) for c in cites] == [
        ("src/hackrl/train/sft.py", 42),
        ("config.py", None),
    ]

    # 4. Stream loop yields `normalized` BEFORE `usage` so Live stops before footer prints
    orch._is_ollama = False
    orch.api_style = "openai"
    orch.recursion_limit = 5
    orch.budget = TokenBudgetManager(model_name="gpt-4o-mini")
    orch.output_normalizer = OutputNormalizer(tier="tier2")

    async def fake_stream_openai(_messages, force_text=False):
        yield {"type": "content_delta", "text": "## Overview\nDetailed module explanation."}
        # Simulate OpenAI/Gemini final SSE usage chunk where choices == []
        yield {"type": "usage", "usage": {"prompt_tokens": 120, "completion_tokens": 42}}

    orch._stream_openai = fake_stream_openai
    events = [ev async for ev in orch._stream_agent_loop([{"role": "user", "content": "explain interp"}])]
    event_types = [ev["type"] for ev in events]
    assert event_types.index("normalized") < event_types.index("usage")
    assert event_types[-1] == "done"
    usage_ev = next(ev for ev in events if ev["type"] == "usage")
    assert usage_ev["turn"].total_output == 42


async def test_incomplete_table_and_malformed_function_call_auto_continue():
    from src.core.agents.output_normalizer import OutputNormalizer
    from src.core.agents.providers import _is_response_incomplete
    from src.core.agents.token_manager import TokenBudgetManager

    # Exact mid-table cutoff pattern seen on Gemini OpenAI-compat
    truncated_table = (
        "## 2. File-by-File Component Breakdown\n\n"
        "| Module / File Path | Key Classes & Functions | Role & Responsibilities |\n"
        "|---|---|---|\n"
        "| src/hackrl/run_kaggle.py | main(), CLI"
    )
    assert _is_response_incomplete(truncated_table) is True
    assert _is_response_incomplete("```python\ndef foo():\n    pass") is True
    assert _is_response_incomplete("Done.", finish_reason="MALFORMED_FUNCTION_CALL") is True

    complete_table = (
        "## 2. File-by-File Component Breakdown\n\n"
        "| Module / File Path | Key Classes & Functions | Role & Responsibilities |\n"
        "|---|---|---|\n"
        "| src/hackrl/run_kaggle.py | main(), CLI | Launches training and evaluation. |"
    )
    assert _is_response_incomplete(complete_table) is False
    assert _is_response_incomplete("All checks passed cleanly in `src/app.py:12`.") is False

    orch = object.__new__(AgentOrchestrator)
    orch._is_ollama = False
    orch.api_style = "openai"
    orch.recursion_limit = 6
    orch.budget = TokenBudgetManager(model_name="gpt-4o-mini")
    orch.output_normalizer = OutputNormalizer(tier="tier2")

    calls: list[bool] = []

    async def fake_stream_cutoff(_messages, force_text=False):
        calls.append(force_text)
        if len(calls) == 1:
            yield {"type": "content_delta", "text": truncated_table}
            yield {"type": "finish", "reason": "stop"}
        else:
            yield {
                "type": "content_delta",
                "text": " | Launches Kaggle pipeline. |\n| src/hackrl/config.py | Config | Validates bounds. |",
            }
            yield {"type": "finish", "reason": "stop"}

    orch._stream_openai = fake_stream_cutoff
    events = [ev async for ev in orch._stream_agent_loop([{"role": "user", "content": "Explain proj"}])]
    assert calls == [False, True]
    norm_ev = next(ev for ev in events if ev["type"] == "normalized")
    assert "Launches Kaggle pipeline." in norm_ev["content"]
    assert "src/hackrl/config.py" in norm_ev["content"]


async def test_pretool_chatter_stripped_and_live_preview_bounded(monkeypatch):
    from src.cli.commands.chat_cmd import _live_preview_markdown
    from src.core.agents.output_normalizer import OutputNormalizer
    from src.core.agents.token_manager import TokenBudgetManager

    # 1. _live_preview_markdown clamps tall markdown and closes dangling fences
    tall_md = "Intro\n```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40))
    preview = _live_preview_markdown(tall_md, max_lines=10)
    assert preview.markup.startswith("```\n")
    assert len(preview.markup.splitlines()) <= 11  # 1 prepended fence + 10 tail lines

    # 2. _stream_agent_loop excludes pre-tool narration from final normalized text
    orch = object.__new__(AgentOrchestrator)
    orch._is_ollama = False
    orch.api_style = "openai"
    orch.recursion_limit = 6
    orch.budget = TokenBudgetManager(model_name="gpt-4o-mini")
    orch.output_normalizer = OutputNormalizer(tier="tier2")
    orch.vector_store = object()
    orch.graph = object()

    monkeypatch.setattr("src.core.agents.retriever.dispatch_tool", lambda *a, **kw: "src/app.py:1 def f(): pass")

    turn_idx = 0

    async def fake_stream_with_chatter(_messages, force_text=False):
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            yield {"type": "content_delta", "text": "Let me check files first."}
            yield {"type": "tool_call", "id": "tc1", "name": "read_file", "args": {"file_path": "src/app.py"}}
            yield {"type": "finish", "reason": "stop"}
        else:
            yield {"type": "content_delta", "text": "## Blast Radius\n\nConfirmed in `src/app.py:1`."}
            yield {"type": "finish", "reason": "stop"}

    orch._stream_openai = fake_stream_with_chatter
    events = [ev async for ev in orch._stream_agent_loop([{"role": "user", "content": "Impact?"}])]
    norm_ev = next(ev for ev in events if ev["type"] == "normalized")
    assert "Let me check files first." not in norm_ev["content"]
    assert "Confirmed in `src/app.py:1`." in norm_ev["content"]
