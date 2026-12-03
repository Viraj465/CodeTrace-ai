import json
import tiktoken

from src.core.agents.prompts import OLLAMA_SYSTEM_PROMPT, SYSTEM_PROMPT
from src.core.agents.retriever import AgentOrchestrator
from src.core.agents.token_manager import TokenBudgetManager, resolve_tier
from src.core.agents.tool_schemas import create_tool_schemas
from src.core.agents.tools import read_file_impl
from src.core.database.sync_manager import SyncManager


def test_unknown_cloud_model_never_uses_the_8k_local_fallback():
    tier = resolve_tier(model_name="unregistered-cloud-model")

    assert tier.context_window == 32_768
    assert tier.max_output_tokens == 4_096


def test_unknown_cloud_model_uses_explicit_limits():
    tier = resolve_tier(
        model_name="z-ai/glm-5.2",
        context_window_override=131_072,
        max_output_tokens_override=8_192,
    )

    assert tier.context_window == 131_072
    assert tier.max_output_tokens == 8_192


def test_unknown_cloud_model_uses_configured_default():
    tier = resolve_tier(
        model_name="z-ai/glm-5.2",
        default_context_window=32_768,
    )

    assert tier.context_window == 32_768


def test_unknown_ollama_model_does_not_use_cloud_override():
    tier = resolve_tier(
        model_name="unknown-local-model",
        ollama_base_url="http://localhost:11434/v1",
        context_window_override=131_072,
    )

    assert tier.context_window == 8_192


def test_prompts_and_tool_schemas_stay_compact_and_complete():
    enc = tiktoken.get_encoding("cl100k_base")
    sys_tokens = len(enc.encode(SYSTEM_PROMPT))
    ollama_tokens = len(enc.encode(OLLAMA_SYSTEM_PROMPT))
    schema_tokens = len(enc.encode(json.dumps(create_tool_schemas())))

    assert sys_tokens < 950
    assert ollama_tokens < 450
    assert schema_tokens < 800
    assert "grep_codebase" in SYSTEM_PROMPT
    assert "grep_codebase" in OLLAMA_SYSTEM_PROMPT
    assert "File-by-File & Component Breakdown" in SYSTEM_PROMPT
    assert "evidetiknce" not in OLLAMA_SYSTEM_PROMPT


def test_read_file_impl_emits_line_numbers_and_supports_start_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sync = SyncManager(db_dir=str(tmp_path / ".codetrace"))
    target = tmp_path / "src" / "demo.py"
    target.parent.mkdir(parents=True)
    content = "\n".join(f"row_{i}" for i in range(1, 11)) + "\n"
    sync.upsert_file_snapshot(str(target), content, file_hash="h1")

    sliced = read_file_impl("src/demo.py", max_lines=3, start_line=4)
    assert "src/demo.py" in sliced
    assert "4 | row_4" in sliced
    assert "6 | row_6" in sliced
    assert "row_3" not in sliced
    assert "row_7" not in sliced


def test_preflight_relativizes_paths_and_caps_ollama(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sync = SyncManager(db_dir=str(tmp_path / ".codetrace"))
    pairs = []
    for i in range(40):
        fp = tmp_path / "src" / f"mod_{i:02d}.py"
        sync.upsert_file_snapshot(str(fp), f"x = {i}\n", file_hash=f"h{i}")
        pairs.append((str(fp), f"h{i}"))
    sync.update_index_manifest(tmp_path, pairs, supported_file_count=40)

    orch = object.__new__(AgentOrchestrator)
    orch._is_ollama = True
    orch._auto_index_cache = {}
    ctx = orch._build_auto_index_context("explain the project")

    listed = [ln for ln in ctx.splitlines() if ln.startswith("- ")]
    assert 0 < len(listed) <= 24
    assert listed[0] == "- src/mod_00.py"
    assert str(tmp_path) not in ctx


def test_compress_history_compacts_older_tool_blobs_but_keeps_latest():
    mgr = TokenBudgetManager(
        model_name="unknown-local-model",
        ollama_base_url="http://localhost:11434/v1",
    )
    old_blob = "def example_fn(arg_one, arg_two):\n    return arg_one + arg_two\n" * 600
    latest_blob = "def active_fn():\n    return 42\n" * 40
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turn 1"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": old_blob},
        {"role": "assistant", "content": "turn 1 answer"},
        {"role": "user", "content": "turn 2"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": latest_blob},
    ]

    compressed = mgr.compress_history(messages)
    tool_msgs = [m for m in compressed if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    assert "compacted to save context" in tool_msgs[0]["content"]
    assert len(tool_msgs[0]["content"]) < 500
    assert tool_msgs[1]["content"] == latest_blob


def test_ollama_and_cloud_context_commands_and_tiers_are_strictly_isolated(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from src.cli.main import app

    fake_home = tmp_path / "home"
    cfg_dir = fake_home / ".codetrace"
    cfg_dir.mkdir(parents=True)
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    # 1. Ollama resolve_tier ignores both cloud default_context_window and context_window_override
    ollama_tier = resolve_tier(
        model_name="unknown-local-model",
        ollama_base_url="http://localhost:11434/v1",
        default_context_window=65_536,
        context_window_override=131_072,
    )
    assert ollama_tier.context_window == 8_192

    runner = CliRunner()
    cfg_file = cfg_dir / "config.json"

    # 2. On a cloud provider, `codetrace set-ctx` is blocked and never alters config
    cfg_file.write_text(
        json.dumps({"provider": "openrouter", "api_key": "sk-test", "model_name": "z-ai/glm-5.3-flash"}),
        encoding="utf-8",
    )
    res_cloud = runner.invoke(app, ["set-ctx", "16384"])
    assert res_cloud.exit_code == 1
    assert "Ollama models only" in res_cloud.output
    saved_cloud = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "ollama_num_ctx" not in saved_cloud

    # 3. On Ollama, `codetrace set-default-ctx` is blocked and `set-ctx` writes only ollama_num_ctx
    cfg_file.write_text(
        json.dumps({"provider": "ollama", "api_key": "", "model_name": "qwen2.5-coder:7b", "base_url": "http://localhost:11434/v1"}),
        encoding="utf-8",
    )
    res_bad_def = runner.invoke(app, ["set-default-ctx", "16384"])
    assert res_bad_def.exit_code == 1
    assert "cloud models only" in res_bad_def.output

    res_ok_ollama = runner.invoke(app, ["set-ctx", "16384"])
    assert res_ok_ollama.exit_code == 0
    saved_ollama = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved_ollama["ollama_num_ctx"] == 16384
    assert "context_window" not in saved_ollama
    assert "default_context_window" not in saved_ollama


def test_ollama_inline_tool_rescue_repetition_guard_and_fence_closing():
    from src.core.agents.output_normalizer import OutputNormalizer
    from src.core.agents.providers.common import _is_response_incomplete
    from src.core.agents.providers.ollama_native import (
        _extract_inline_ollama_tool_calls,
        _ollama_output_cap,
    )

    assert _ollama_output_cap(8_192) == 2_048
    assert _ollama_output_cap(16_384) == 4_096

    # Valid inline JSON tool call is rescued and stripped from prose
    inline_text = (
        "Let's check precision settings:\n"
        '```json\n{"name": "grep_codebase", "arguments": {"pattern": "bfloat16"}}\n```'
    )
    calls, cleaned = _extract_inline_ollama_tool_calls(inline_text, {"grep_codebase", "read_file"})
    assert len(calls) == 1
    assert calls[0]["name"] == "grep_codebase"
    assert calls[0]["args"] == {"pattern": "bfloat16"}
    assert "grep_codebase" not in cleaned

    # Runaway 1000-char regex in inline tool JSON is rejected AND never triggers auto-continuation
    runaway = (
        'Step 1:\n```json\n{"name": "grep_codebase", "arguments": {"pattern": "'
        + "|np\\.random\\.randint\\(\\[.*\\]\\)" * 40
    )
    bad_calls, _ = _extract_inline_ollama_tool_calls(runaway + '"}}```', {"grep_codebase"})
    assert bad_calls == []
    assert _is_response_incomplete(runaway, finish_reason="length") is False

    # Unclosed or inline-closed code fences are normalized cleanly for Rich Markdown
    norm = OutputNormalizer()
    fixed = norm.normalize("## Example\n```py def f(x):\n    return x * 2")
    assert fixed.endswith("```")
    assert "```python\ndef f(x):" in fixed
