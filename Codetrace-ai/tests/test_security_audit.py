"""
Automated security regression tests covering pre-release audit remediations.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from src.backend.chat_store import ChatStore
from src.cli import config_helpers
from src.cli.main import app as cli_app
from src.cli.project_helpers import _redact_url_creds, clone_repo
from src.cli.visualization_template import render as render_viz
from src.core.agents.retriever import AgentOrchestrator
from src.core.agents.tools import (
    _validate_write_target,
    clear_pending_writes,
    get_pending_writes,
    git_diff_impl,
    propose_write_impl,
    read_file_impl,
    write_file_impl,
)
from src.core.database.sync_manager import SyncManager
from src.core.graph.builder import CodeGraph
from src.core.subprocess_utils import resolve_system_binary
from src.ignore import _is_always_ignored_file, read_gitignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# 1. Stored / DOM XSS & External CDN SRI (visualization_template.py)


def test_visualization_escapes_xss_payloads_and_pins_d3_sri():
    evil_title = '</title><script>alert("xss1")</script>'
    evil_folder = '<img src=x onerror=alert("xss2")>'
    evil_file = '</script><script>alert("xss3")</script>.py'
    evil_sym = '<svg onload=alert("xss4")>'

    html_out = render_viz({
        "projectName": evil_title,
        "folders": [
            {
                "id": evil_folder,
                "name": evil_folder,
                "fileCount": 1,
                "symbolCount": 1,
                "types": {"function": 1},
                "dominantType": "function",
            }
        ],
        "folderEdges": [
            {
                "source": evil_folder,
                "target": evil_folder,
                "weight": 1,
                "calls": [
                    {
                        "sourceName": evil_sym,
                        "targetName": evil_sym,
                        "sourceFile": evil_file,
                        "targetFile": evil_file,
                    }
                ],
            }
        ],
        "files": [
            {
                "path": evil_file,
                "folder": evil_folder,
                "name": evil_file,
                "symbols": [{"id": "x", "name": evil_sym, "type": "function"}],
            }
        ],
        "totalSymbols": 1,
        "totalFiles": 1,
        "totalFolders": 1,
        "totalConnections": 1,
    })

    # <title> must escape HTML characters
    assert '<script>alert("xss1")</script>' not in html_out
    assert "&lt;/title&gt;&lt;script&gt;" in html_out

    # Embedded JSON must escape <, >, &
    assert "</script><script>" not in html_out
    assert "<img src=x onerror=" not in html_out
    assert "<svg onload=" not in html_out
    assert "\\u003c/script\\u003e" in html_out
    assert "\\u003cimg src=x" in html_out

    # Dynamic JS rendering must not assemble untrusted fields via innerHTML or inline onclick
    assert "tooltipEl.innerHTML" not in html_out
    assert "sbTypes.innerHTML" not in html_out
    assert "sbBody.innerHTML" not in html_out
    assert 'onclick="' not in html_out

    # Pinned D3 v7.9.0 with SRI and no Google Fonts leak
    assert "d3@7.9.0" in html_out
    assert 'integrity="sha384-' in html_out
    assert 'crossorigin="anonymous"' in html_out
    assert 'referrerpolicy="no-referrer"' in html_out
    assert "fonts.googleapis.com" not in html_out
    assert "fonts.gstatic.com" not in html_out


# 2. Write Tool Containment & Sensitive Path Blocking (tools.py)


@pytest.mark.parametrize(
    "bad_path",
    [
        ".git/config",
        ".git/hooks/pre-commit",
        "nested/.git/hooks/post-checkout",
        ".codetrace/constraints.yaml",
        ".vscode/tasks.json",
        ".cursor/mcp.json",
        ".idea/workspace.xml",
        ".mcp.json",
        "sub/.mcp.json",
        ".env",
        ".env.local",
        ".env.production",
        "certs/server.pem",
        "keys/private.key",
        "certs/bundle.p12",
        "certs/bundle.pfx",
        "id_rsa",
        "keys/id_rsa.pub",
        "id_ed25519",
        "evil.dylib",
        "evil.pyd",
        "evil.dll",
        "evil.exe",
        "evil.so",
    ],
)
def test_write_and_propose_block_sensitive_and_binary_paths(tmp_path, monkeypatch, bad_path):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    clear_pending_writes()

    res_write_none = write_file_impl(bad_path, "evil", project_root=None)
    res_write_root = write_file_impl(bad_path, "evil", project_root=str(project))
    res_propose = propose_write_impl(bad_path, "evil")

    assert res_write_none.startswith("Blocked:"), (bad_path, res_write_none)
    assert res_write_root.startswith("Blocked:"), (bad_path, res_write_root)
    assert res_propose.startswith("Blocked:"), (bad_path, res_propose)
    assert get_pending_writes() == []


def test_write_file_impl_none_project_root_still_enforces_cwd_containment(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    outside = tmp_path / "outside.txt"
    monkeypatch.chdir(project)

    res1 = write_file_impl("../outside.txt", "pwn", project_root=None)
    res2 = write_file_impl(str(outside), "pwn", project_root=None)
    assert res1.startswith("Blocked:")
    assert res2.startswith("Blocked:")
    assert not outside.exists()


def test_propose_write_stores_normalized_resolved_path(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    (project / "src").mkdir(parents=True)
    monkeypatch.chdir(project)
    clear_pending_writes()

    res = propose_write_impl("src/../src/app.py", "x = 1\n")
    assert res.startswith("Proposed:")
    pending = get_pending_writes()
    assert len(pending) == 1
    assert pending[0]["file_path"] == str((project / "src" / "app.py").resolve())
    clear_pending_writes()


def test_validate_write_target_blocks_symlinks(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    target = project / "link.txt"
    monkeypatch.chdir(project)
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "link.txt")

    with pytest.raises(ValueError, match="symlink"):
        _validate_write_target("link.txt", str(project))


@pytest.mark.parametrize(
    "bad_path",
    [
        "evil.exe ",
        "evil.exe.",
        "priv.key ",
        "priv.key.",
        ".env ",
        ".env.",
        ".mcp.json.",
        ".mcp.json ",
        ".git.\\hooks\\pre-commit",
        ".git./hooks/pre-commit",
        "foo.py:evil_stream",
        "evil.exe:stream",
        ".env:stream",
        "CON.txt",
        "nul.py",
        "sub/LPT1.txt",
        ".claude/settings.json",
        "credentials.json",
        "sub/CREDENTIALS.JSON",
        "foo\n.py",
        "foo\x00.py",
    ],
)
def test_write_and_propose_block_ntfs_tricks_ads_reserved_and_blocklist_parity(tmp_path, monkeypatch, bad_path):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    clear_pending_writes()

    res_write_none = write_file_impl(bad_path, "evil", project_root=None)
    res_write_root = write_file_impl(bad_path, "evil", project_root=str(project))
    res_propose = propose_write_impl(bad_path, "evil")

    assert res_write_none.startswith("Blocked:"), (bad_path, res_write_none)
    assert res_write_root.startswith("Blocked:"), (bad_path, res_write_root)
    assert res_propose.startswith("Blocked:"), (bad_path, res_propose)
    assert get_pending_writes() == []
    assert list(project.iterdir()) == []


# 3. Untrusted .env Isolation & Secret-File Indexing Prevention


def test_cwd_dotenv_is_not_loaded_on_cli_import(tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    untrusted_repo = tmp_path / "untrusted_repo"
    untrusted_repo.mkdir()
    (untrusted_repo / ".env").write_text("CODETRACE_UNTRUSTED_ENV_TEST=pwned\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("CODETRACE_UNTRUSTED_ENV_TEST", None)
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", "import os, src.cli.main; print(os.environ.get('CODETRACE_UNTRUSTED_ENV_TEST', 'SAFE'))"],
        cwd=untrusted_repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "SAFE"


def test_user_codetrace_dotenv_is_loaded_without_override(tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".codetrace").mkdir(parents=True)
    (fake_home / ".codetrace" / ".env").write_text(
        "CODETRACE_HOME_ENV_TEST=from_home\nCODETRACE_PRESERVED_TEST=from_file\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["CODETRACE_PRESERVED_TEST"] = "from_env"
    env.pop("CODETRACE_HOME_ENV_TEST", None)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, src.cli.main; print(os.environ.get('CODETRACE_HOME_ENV_TEST'), os.environ.get('CODETRACE_PRESERVED_TEST'))",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "from_home from_env"


def test_ignore_always_blocks_secrets_and_emits_no_deprecation_warnings(tmp_path):
    secret_files = [
        ".env",
        ".env.local",
        ".env.production",
        "server.pem",
        "private.key",
        "cert.p12",
        "cert.pfx",
        "id_rsa",
        "id_rsa.pub",
        "id_ed25519",
        "credentials.json",
        ".mcp.json",
    ]
    for name in secret_files:
        (tmp_path / name).write_text("SECRET=123\n", encoding="utf-8")
        assert _is_always_ignored_file(name), name

    (tmp_path / "app.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    assert not _is_always_ignored_file("app.py")

    # Even if a malicious .gitignore attempts to un-ignore .env, it stays blocked.
    (tmp_path / ".gitignore").write_text("!.env\n!.env.local\n", encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        spec = read_gitignore(str(tmp_path))

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []

    kept = CodeGraph().filter_paths(
        [tmp_path / name for name in [*secret_files, "app.py"]],
        repo_root=tmp_path,
    )
    assert kept == [tmp_path / "app.py"]
    assert all(spec.match_file(name) for name in secret_files)


def test_codegraph_filter_paths_blocks_uppercase_secrets_and_ignored_dirs_directly(tmp_path):
    (tmp_path / ".gitignore").write_text(
        "!.env\n!.ENV\n!*.key\n!*.KEY\n!credentials.json\n!CREDENTIALS.JSON\n!.mcp.json\n",
        encoding="utf-8",
    )
    secret_rel_paths = [
        ".ENV",
        ".ENV.PRODUCTION",
        "SERVER.KEY",
        "CREDENTIALS.JSON",
        "CERT.PEM",
        "ID_RSA",
        ".MCP.JSON",
        ".CLAUDE/settings.json",
        ".GIT/config",
        ".CURSOR/mcp.json",
        "NODE_MODULES/pkg/index.js",
    ]
    paths = [tmp_path / rel for rel in secret_rel_paths]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("SECRET=1\n", encoding="utf-8")

    good = tmp_path / "src" / "main.py"
    good.parent.mkdir(parents=True, exist_ok=True)
    good.write_text("x = 1\n", encoding="utf-8")

    graph = CodeGraph()
    kept = graph.filter_paths([*paths, good], repo_root=tmp_path)
    assert kept == [good]


# 4. Windows CWD Binary Hijacking & Git Config RCE


def test_resolve_system_binary_never_selects_cwd_executable(tmp_path, monkeypatch):
    evil_dir = tmp_path / "untrusted"
    evil_dir.mkdir()
    for name in ("git.bat", "git.exe", "nvidia-smi.bat", "nvidia-smi.exe", "git", "nvidia-smi"):
        p = evil_dir / name
        p.write_text("@echo evil\n", encoding="utf-8")
        try:
            p.chmod(0o755)
        except OSError:
            pass

    monkeypatch.chdir(evil_dir)
    monkeypatch.setenv("PATH", f".{os.pathsep}{evil_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    resolved_git = resolve_system_binary("git")
    resolved_nv = resolve_system_binary("nvidia-smi")

    if resolved_git is not None:
        assert Path(resolved_git).resolve().parent != evil_dir.resolve()
    if resolved_nv is not None:
        assert Path(resolved_nv).resolve().parent != evil_dir.resolve()


def test_git_diff_uses_safe_flags_and_cwd_hardened_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        res = MagicMock()
        res.returncode = 0
        res.stdout = ""
        res.stderr = ""
        return res

    monkeypatch.setattr("src.core.agents.tools._resolve_system_binary", lambda n: "/usr/bin/git")
    monkeypatch.setattr("src.core.agents.tools.subprocess.run", fake_run)

    out = git_diff_impl("HEAD")
    assert out == "No changes found."
    assert captured["cmd"][:6] == [
        "/usr/bin/git",
        "-c",
        "core.fsmonitor=false",
        "-C",
        str(tmp_path.resolve()),
        "diff",
    ]
    assert "--no-ext-diff" in captured["cmd"]
    assert captured["cmd"][-2:] == ["HEAD", "--"]
    if sys.platform == "win32":
        assert captured["env"].get("NoDefaultCurrentDirectoryInExePath") == "1"


# 5. URL Validation, Gemini Header, OpenRouter Host Check & --offline Enforcement


def test_validate_http_url_rejects_non_http_schemes():
    for bad in (
        "file:///etc/passwd",
        "ftp://example.com/a",
        "javascript:alert(1)",
        "not-a-url",
        "http://evil.com\nX-Injected: 1",
        "http://evil.com\r\nHost: x",
        "http://evil.com\x00/v1",
        "https://evil.com\t/v1",
        "https://evil.com\n",
    ):
        with pytest.raises(ValueError):
            config_helpers.validate_http_url(bad)

    assert config_helpers.validate_http_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
    assert config_helpers._fetch_provider_models("custom", "k", base_url="file:///etc/passwd") == []


def test_gemini_model_fetch_uses_header_not_query_param(monkeypatch):
    captured = {}

    def fake_get(url, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers or {}
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]
        }
        return resp

    monkeypatch.setattr(config_helpers.httpx, "get", fake_get)
    models = config_helpers._fetch_provider_models("gemini", "AIzaFakeTestKey123")

    assert models == ["gemini-2.5-flash"]
    assert "key=" not in captured["url"]
    assert "AIzaFakeTestKey123" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "AIzaFakeTestKey123"


def test_openrouter_headers_require_exact_hostname(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".codetrace").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    def build_client_for(base_url: str):
        (home / ".codetrace" / "config.json").write_text(
            json.dumps({
                "provider": "custom",
                "api_key": "sk-test",
                "model_name": "m",
                "base_url": base_url,
            }),
            encoding="utf-8",
        )
        orch = AgentOrchestrator(MagicMock(), MagicMock())
        return orch._build_client()

    spoofed = build_client_for("https://evil.com/?openrouter.ai")
    assert "HTTP-Referer" not in spoofed.headers
    assert "X-Title" not in spoofed.headers

    spoofed2 = build_client_for("https://openrouter.ai.evil.com/api/v1")
    assert "HTTP-Referer" not in spoofed2.headers

    legit = build_client_for("https://openrouter.ai/api/v1")
    assert legit.headers.get("HTTP-Referer") == "https://github.com/Viraj465/CodeTrace-ai"
    assert legit.headers.get("X-Title") == "CodeTrace-ai"


def test_chat_offline_refuses_non_local_endpoints(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".codetrace").mkdir(parents=True)
    proj = tmp_path / "proj"
    (proj / ".codetrace").mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(proj)
    SyncManager(db_dir=str(proj / ".codetrace")).set_metadata("manifest_hash", "abc")

    runner = CliRunner()

    # Cloud provider must fail closed with exit code 1
    (home / ".codetrace" / "config.json").write_text(
        json.dumps({"provider": "openai", "api_key": "sk-test", "model_name": "gpt-4o"}),
        encoding="utf-8",
    )
    res_cloud = runner.invoke(cli_app, ["chat", "--offline"])
    assert res_cloud.exit_code == 1
    assert "refuses non-local" in res_cloud.output

    # Remote Ollama host must also fail closed
    (home / ".codetrace" / "config.json").write_text(
        json.dumps({"provider": "ollama", "api_key": "", "model_name": "llama3", "base_url": "http://10.0.0.5:11434/v1"}),
        encoding="utf-8",
    )
    res_remote_ollama = runner.invoke(cli_app, ["chat", "--offline"])
    assert res_remote_ollama.exit_code == 1
    assert "refuses non-local" in res_remote_ollama.output

    # First-time run without existing config.json must still fail closed after ensure_config()
    cfg_file = home / ".codetrace" / "config.json"
    cfg_file.unlink()
    monkeypatch.setattr(
        "src.cli.main.ensure_config",
        lambda: cfg_file.write_text(
            json.dumps({"provider": "openai", "api_key": "sk-test", "model_name": "gpt-4o"}),
            encoding="utf-8",
        ),
    )
    res_first_time_cloud = runner.invoke(cli_app, ["chat", "--offline"])
    assert res_first_time_cloud.exit_code == 1
    assert "refuses non-local" in res_first_time_cloud.output

    # If ensure_config leaves config.json missing, --offline must still fail closed
    cfg_file.unlink()
    monkeypatch.setattr("src.cli.main.ensure_config", lambda: None)
    res_missing_cfg = runner.invoke(cli_app, ["chat", "--offline"])
    assert res_missing_cfg.exit_code == 1
    assert "--offline" in res_missing_cfg.output


# 6. Git Clone Hardening & Credential Redaction


def test_clone_repo_blocks_option_and_ext_injection_and_redacts_creds(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="invalid clone URL"):
        clone_repo("--upload-pack=touch pwn", dest=tmp_path / "r1")

    with pytest.raises(RuntimeError, match="ext::"):
        clone_repo("ext::sh -c touch% pwn", dest=tmp_path / "r2")

    assert _redact_url_creds("https://user:s3cr3t@github.com/org/repo.git") == "https://***@github.com/org/repo.git"
    assert _redact_url_creds("git@github.com:org/repo.git") == "git@github.com:org/repo.git"

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        res = MagicMock()
        res.returncode = 1
        res.stderr = "fatal: authentication failed for https://alice:tok123@github.com/org/repo.git"
        return res

    monkeypatch.setattr("src.cli.project_helpers.resolve_system_binary", lambda n: "/usr/bin/git")
    monkeypatch.setattr("src.cli.project_helpers.subprocess.run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        clone_repo("https://alice:tok123@github.com/org/repo.git", dest=tmp_path / "r3")

    assert "tok123" not in str(exc_info.value)
    assert "https://***@github.com/org/repo.git" in str(exc_info.value)
    assert "-c" in captured["cmd"] and "protocol.ext.allow=never" in captured["cmd"]
    assert "--" in captured["cmd"]
    dash_idx = captured["cmd"].index("--")
    assert captured["cmd"][dash_idx + 1] == "https://alice:tok123@github.com/org/repo.git"
    assert captured["env"].get("GIT_TERMINAL_PROMPT") == "0"


# 7. SQLite LIKE Escaping, Foreign Keys, Max-Lines Clamp & CLI Entrypoint


def test_sqlite_like_wildcards_escaped_and_foreign_keys_enforced(tmp_path):
    sync = SyncManager(db_dir=str(tmp_path / ".codetrace"))
    sync.upsert_file_snapshot("a_b%c.py", "one", file_hash="h1")
    sync.upsert_file_snapshot("axbyc.py", "two", file_hash="h2")
    assert sync.list_indexed_files(query="a_b%c") == ["a_b%c.py"]

    store = ChatStore(tmp_path / "chat.db")
    try:
        sid = store.create_session("proj")
        store.add_message(sid, "user", "status 100%_done")
        store.add_message(sid, "user", "status 100Xdone")
        hits = store.search("100%_done")
        assert len(hits) == 1
        assert hits[0]["content"] == "status 100%_done"

        with pytest.raises(sqlite3.IntegrityError):
            store.add_message("nonexistent", "user", "orphan")
    finally:
        store.close()


def test_read_file_impl_clamps_max_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sync = SyncManager(db_dir=str(tmp_path / ".codetrace"))
    target = tmp_path / "sample.py"
    sync.upsert_file_snapshot(str(target), "line1\nline2\nline3\n", file_hash="h1")

    out_zero = read_file_impl("sample.py", max_lines=0)
    assert "line1" in out_zero
    assert "line2" not in out_zero


def test_python_module_mcp_subcommand_reachable(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "mcp", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout is not None and "Start the Codetrace MCP server" in proc.stdout
