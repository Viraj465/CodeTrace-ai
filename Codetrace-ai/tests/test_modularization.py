"""Modularization invariants: lightweight imports, dynamic paths, facades, and module size bounds."""

from __future__ import annotations

import pathlib
import subprocess
import sys

from src.config import (
    LLMConfig,
    VectorStoreConfig,
    check_local_ollama_only,
    get_project_db_dir,
    get_repo_cache_root,
    get_user_codetrace_dir,
    get_user_config_path,
    get_user_env_path,
)
from src.constants import CODETRACE_DIR_NAME, EXTENSIONS_MAP, PROVIDER_REGISTRY


def test_constants_and_config_have_no_heavy_imports():
    code = (
        "import sys, src.constants, src.config; "
        "bad = [m for m in ('torch', 'chromadb', 'litellm', 'sentence_transformers') if m in sys.modules]; "
        "assert not bad, f'Heavy modules imported eagerly: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_main_has_no_heavy_eager_imports():
    code = (
        "import sys, src.cli.main; "
        "bad = [m for m in ('torch', 'sentence_transformers', 'transformers', "
        "'chromadb', 'flashrank', 'litellm', 'networkx', 'sqlglot') if m in sys.modules]; "
        "assert not bad, f'Heavy modules imported eagerly on CLI boot: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_dynamic_config_paths_respect_monkeypatched_home(tmp_path, monkeypatch):
    fake_home = tmp_path / "custom_home"
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))

    assert get_user_codetrace_dir() == fake_home / CODETRACE_DIR_NAME
    assert get_user_config_path() == fake_home / CODETRACE_DIR_NAME / "config.json"
    assert get_user_env_path() == fake_home / CODETRACE_DIR_NAME / ".env"
    assert get_repo_cache_root() == fake_home / CODETRACE_DIR_NAME / "repos"

    proj = tmp_path / "repo"
    assert get_project_db_dir(proj) == proj / CODETRACE_DIR_NAME


def test_llm_config_roundtrip_and_local_ollama_guard():
    cfg = LLMConfig.from_dict({"provider": "gemini", "api_key": "sk-test"})
    assert cfg.model_name == PROVIDER_REGISTRY["gemini"]["default_model"]
    assert cfg.base_url == PROVIDER_REGISTRY["gemini"]["base_url"]
    assert cfg.api_style == "openai"

    roundtrip = LLMConfig.from_dict(cfg.to_dict())
    assert roundtrip == cfg

    ok_local, _ = check_local_ollama_only({"provider": "ollama", "base_url": "http://localhost:11434/v1"})
    assert ok_local is True

    ok_cloud, _ = check_local_ollama_only({"provider": "openai"})
    assert ok_cloud is False

    ok_remote, _ = check_local_ollama_only({"provider": "ollama", "base_url": "http://10.0.0.5:11434/v1"})
    assert ok_remote is False

    vs_cfg = VectorStoreConfig()
    assert vs_cfg.persist_dir.endswith("chroma")


def test_facade_reexports_preserve_backward_compatibility():
    from src import file_extension, ignore
    from src.cli import config_helpers, main as cli_main
    from src.core.agents import retriever, token_manager, tools

    assert file_extension.EXTENSIONS_MAP is EXTENSIONS_MAP
    assert ".git" in ignore.ALWAYS_IGNORE_DIRS

    for attr in ("ModelTier", "TurnUsage", "SessionUsage", "TokenBudgetManager", "resolve_tier"):
        assert hasattr(token_manager, attr)

    for attr in (
        "create_tool_schemas",
        "create_anthropic_tool_schemas",
        "write_file_impl",
        "propose_write_impl",
        "summarize_file_blast_radius",
        "git_diff_impl",
        "dispatch_tool",
        "_validate_write_target",
    ):
        assert hasattr(tools, attr)

    for attr in (
        "AgentOrchestrator",
        "PROVIDER_REGISTRY",
        "describe_exception",
        "_humanize_tool_call",
        "_normalize_text_content",
    ):
        assert hasattr(retriever, attr)

    for attr in ("DEFAULT_PROVIDER_MODELS", "register_mcp", "discover_mcp_servers", "sync_mcp_configs"):
        assert hasattr(config_helpers, attr)

    cmd_names = {cmd.name or cmd.callback.__name__ for cmd in cli_main.app.registered_commands}
    assert {
        "chat",
        "init",
        "register-mcp",
        "index",
        "config",
        "set-ctx",
        "set-default-ctx",
        "set-model-limits",
        "visualize",
        "history",
        "export",
        "mcp",
        "eval",
    }.issubset(cmd_names)


def test_module_line_counts_stay_maintainable():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    oversized: list[tuple[str, int]] = []
    for base in ("src", "codetrace_mcp"):
        for py_file in sorted((repo_root / base).rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            if rel == "src/cli/visualization_template.py":
                continue
            line_count = len(py_file.read_text(encoding="utf-8").splitlines())
            if line_count > 560:
                oversized.append((rel, line_count))
    assert not oversized, f"Modules exceed 560-line limit: {oversized}"
