import io
import json
import time
from pathlib import Path

import pytest
from rich.console import Console

from src.cli import loading_hints


@pytest.fixture(autouse=True)
def _reset_hints_state(monkeypatch, tmp_path):
    loading_hints._reset_for_tests()
    monkeypatch.delenv("CODETRACE_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("CODETRACE_NO_TIPS", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    yield
    loading_hints._reset_for_tests()


def test_offline_uses_builtin_and_never_fetches(monkeypatch, tmp_path):
    called = False

    def boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("network fetch must not run when offline")

    monkeypatch.setattr(loading_hints.urllib.request, "urlopen", boom)
    monkeypatch.setenv("CODETRACE_OFFLINE", "1")

    hints = loading_hints.load_hints(cache_dir=tmp_path)

    assert len(hints["verbs"]) == 10
    assert hints["verbs"] == list(loading_hints._BUILTIN_VERBS)
    assert called is False
    assert loading_hints._refresh_started is False


def test_fresh_cache_is_read(monkeypatch, tmp_path):
    called = False

    def boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("network fetch must not run when cache is fresh")

    monkeypatch.setattr(loading_hints.urllib.request, "urlopen", boom)
    payload = {
        "fetched_at": time.time(),
        "verbs": ["Analyzing", "Indexing"],
        "tips": [{"text": "Keep functions small.", "tags": ["backend"]}],
    }
    (tmp_path / "hints.json").write_text(json.dumps(payload), encoding="utf-8")

    hints = loading_hints.load_hints(cache_dir=tmp_path)

    assert hints["verbs"] == ["Analyzing", "Indexing"]
    assert hints["tips"] == [{"text": "Keep functions small.", "tags": ["backend"]}]
    assert called is False


def test_corrupt_cache_falls_back(tmp_path):
    cache_file = tmp_path / "hints.json"
    cache_file.write_text("{not json", encoding="utf-8")

    hints = loading_hints.load_hints(cache_dir=tmp_path, allow_refresh=False)
    assert hints["verbs"] == list(loading_hints._BUILTIN_VERBS)

    loading_hints._reset_for_tests()
    cache_file.write_text(
        json.dumps({"fetched_at": time.time(), "verbs": "not-a-list", "tips": ["ok"]}),
        encoding="utf-8",
    )
    hints = loading_hints.load_hints(cache_dir=tmp_path, allow_refresh=False)
    assert hints["verbs"] == list(loading_hints._BUILTIN_VERBS)

    loading_hints._reset_for_tests()
    cache_file.write_text(
        json.dumps({"fetched_at": time.time(), "verbs": ["Ok"], "tips": ["x" * 150]}),
        encoding="utf-8",
    )
    hints = loading_hints.load_hints(cache_dir=tmp_path, allow_refresh=False)
    assert hints["verbs"] == list(loading_hints._BUILTIN_VERBS)


def test_atomic_write_leaves_no_tmp(tmp_path):
    target = tmp_path / "nested" / "hints.json"
    payload = {"hello": "world", "count": 42}

    loading_hints._write_json_atomic(target, payload)

    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert list(target.parent.glob("*.tmp")) == []


def test_tip_rotation_no_repeat(tmp_path):
    hints = loading_hints._builtin_hints()
    seen = [loading_hints.pick_tip(hints, set(), cache_dir=tmp_path) for _ in range(8)]

    assert len(set(seen)) == 8
    ninth = loading_hints.pick_tip(hints, set(), cache_dir=tmp_path)
    assert ninth != seen[-1]


def test_context_preference(tmp_path):
    hints = loading_hints._builtin_hints()
    tip = loading_hints.pick_tip(hints, preferred={"frontend"}, cache_dir=tmp_path)
    frontend_texts = {
        t["text"] for t in hints["tips"] if "frontend" in t["tags"]
    }

    assert tip in frontend_texts
    assert "frontend" in loading_hints.infer_context_tags(
        query="why does my React component re-render"
    )
    assert "ai" in loading_hints.infer_context_tags(extensions={".ipynb"})


def test_asset_file_valid():
    asset_path = Path(__file__).parents[1] / "assets" / "loading-hints.json"
    raw = json.loads(asset_path.read_text(encoding="utf-8"))
    validated = loading_hints._validate(raw)

    assert validated is not None
    assert len(validated["verbs"]) >= 25
    assert len(validated["tips"]) >= 25
    assert loading_hints.HINTS_URL.startswith(
        "https://raw.githubusercontent.com/Viraj465/CodeTrace-ai/main/"
    )
    assert loading_hints.HINTS_URL.endswith("assets/loading-hints.json")


def test_indicator_noop_on_non_tty_and_renders_tip(monkeypatch):
    monkeypatch.setenv("CODETRACE_OFFLINE", "1")

    non_tty_buf = io.StringIO()
    non_tty_console = Console(file=non_tty_buf)
    ind_noop = loading_hints.LoadingIndicator(non_tty_console, query="react component")
    ind_noop.start(tool="grep_codebase", detail="searching")
    ind_noop.stop()
    assert non_tty_buf.getvalue() == ""

    tty_buf = io.StringIO()
    tty_console = Console(file=tty_buf, force_terminal=True, width=100)
    ind = loading_hints.LoadingIndicator(tty_console, query="react component")
    ind.start(tool="grep_codebase", detail="searching")
    ind._started -= 2.0
    tty_console.print(ind._render())
    ind.stop()

    rendered = tty_buf.getvalue()
    assert "grep_codebase" in rendered
    assert "Tip:" in rendered

    monkeypatch.setenv("CODETRACE_NO_TIPS", "1")
    no_tip_buf = io.StringIO()
    no_tip_console = Console(file=no_tip_buf, force_terminal=True, width=100)
    ind_no_tip = loading_hints.LoadingIndicator(no_tip_console, query="react component")
    ind_no_tip.start(tool="grep_codebase")
    ind_no_tip._started -= 2.0
    no_tip_console.print(ind_no_tip._render())
    ind_no_tip.stop()

    assert "Tip:" not in no_tip_buf.getvalue()
