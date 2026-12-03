import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from rich.console import Console

from src.cli.diff_viewer import (
    build_review_payload,
    render_diff_review_html,
    run_interactive_diff_review,
)


class _DummyGraph:
    def __init__(self):
        import networkx as nx

        self.direct_graph = nx.DiGraph()
        self.direct_graph.add_node("src/auth.py:login", file="src/auth.py", type="function")
        self.direct_graph.add_node("src/api.py:handle", file="src/api.py", type="function")

    def get_all_downstream_dependents(self, node_id: str) -> list[dict]:
        if node_id == "src/auth.py:login":
            return [{"symbol": "src/api.py:handle", "file": "src/api.py", "type": "function", "depth": 1}]
        return []


def test_build_review_payload_intraline_diff_xss_and_blast_radius(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    auth_py = src_dir / "auth.py"
    auth_py.write_text("def login(user):\n    return user == 'admin'\n", encoding="utf-8")

    new_py = src_dir / "extra.py"
    pending = [
        {
            "file_path": str(auth_py),
            "content": "def login(user, strict=True):\n    return user == 'admin' and strict\n",
            "diff": [],
            "is_new_file": False,
        },
        {
            "file_path": str(new_py),
            "content": "x = '</script><img onerror=alert(1)>'\n",
            "diff": [],
            "is_new_file": True,
        },
    ]

    payload = build_review_payload(pending, project_root=tmp_path, graph=_DummyGraph())
    assert payload["totalFiles"] == 2
    assert payload["totalAdditions"] == 3
    assert payload["totalDeletions"] == 2

    mod_file = payload["files"][0]
    assert mod_file["relPath"] == "src/auth.py"
    assert mod_file["dependents"] == [{"file": "src/api.py", "symbols": 1}]
    hunk_rows = mod_file["chunks"][0]["rows"]
    assert any('<mark class="hl-add">' in r["html"] for r in hunk_rows if r["type"] == "add")

    html = render_diff_review_html(payload, csrf_token="tok_test")
    assert "</script><img" not in html
    assert html.count("</script>") == 1
    assert "\\u0026lt;/script\\u0026gt;" in html
    assert "content-visibility:auto" in html
    assert "contain-intrinsic-size" in html
    assert "@supports not (accent-color:" in html


def test_loopback_review_server_enforces_csrf_and_returns_approved_indices(tmp_path):
    f0 = tmp_path / "a.py"
    f1 = tmp_path / "b.py"
    pending = [
        {"file_path": str(f0), "content": "a = 1\n", "diff": [], "is_new_file": True},
        {"file_path": str(f1), "content": "b = 2\n", "diff": [], "is_new_file": True},
    ]

    con = Console(file=io.StringIO())
    client_errors: list[Exception] = []

    def _simulate_browser_client(url: str, token: str) -> None:
        def _worker():
            try:
                base = url.split("?")[0].rstrip("/")
                # 1. Missing token on GET must return 403
                try:
                    urllib.request.urlopen(base + "/", timeout=3)
                    raise AssertionError("Expected 403 without token")
                except urllib.error.HTTPError as e:
                    assert e.code == 403

                # 2. Valid token on GET returns 200 HTML
                with urllib.request.urlopen(url, timeout=3) as resp:
                    assert resp.status == 200
                    body_html = resp.read().decode("utf-8")
                    assert "Patch Review Studio" in body_html

                # 3. Wrong token on POST /submit must return 403
                bad_req = urllib.request.Request(
                    base + "/submit",
                    data=b'{"approved":[0]}',
                    headers={"Content-Type": "application/json", "X-CodeTrace-Token": "wrong"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(bad_req, timeout=3)
                    raise AssertionError("Expected 403 on bad POST token")
                except urllib.error.HTTPError as e:
                    assert e.code == 403

                # 4. Valid POST /submit approves only index 1 and unblocks server
                ok_req = urllib.request.Request(
                    base + "/submit",
                    data=json.dumps({"approved": [1, 99, -1, True]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-CodeTrace-Token": token},
                    method="POST",
                )
                with urllib.request.urlopen(ok_req, timeout=3) as resp:
                    assert resp.status == 200
                    data = json.loads(resp.read().decode("utf-8"))
                    assert data == {"ok": True, "approvedCount": 1}
            except Exception as exc:
                client_errors.append(exc)

        threading.Thread(target=_worker, daemon=True).start()

    approved = run_interactive_diff_review(
        con,
        pending,
        project_root=tmp_path,
        open_browser=False,
        timeout_seconds=5.0,
        ready_callback=_simulate_browser_client,
    )

    assert client_errors == []
    assert approved == {1}


def test_diff_mode_terminal_env_triggers_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("CODETRACE_DIFF_MODE", "terminal")
    con = Console(file=io.StringIO(), force_terminal=True)
    pending = [{"file_path": str(tmp_path / "a.py"), "content": "x = 1\n", "diff": [], "is_new_file": True}]

    res = run_interactive_diff_review(con, pending, project_root=tmp_path, open_browser=True)
    assert res is None


def test_propose_write_deduplicates_repeated_writes_to_same_file(tmp_path, monkeypatch):
    from src.core.agents.tools import (
        clear_pending_writes,
        get_pending_writes,
        propose_write_impl,
        read_file_impl,
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests").mkdir()
    clear_pending_writes()
    try:
        v1 = "def test_a():\n    assert 1 == 1\n"
        v2 = "def test_a():\n    assert 1 == 1\n\ndef test_b():\n    assert 2 == 2\n"

        res1 = propose_write_impl("tests/test_suite.py", v1)
        res2 = propose_write_impl("tests/test_suite.py", v1)
        res3 = propose_write_impl("./tests/../tests/test_suite.py", v2)

        assert res1.startswith("Proposed:")
        assert "already staged" in res2
        assert res3.startswith("Proposed:")

        pending = get_pending_writes()
        assert len(pending) == 1
        assert pending[0]["content"] == v2

        staged_read = read_file_impl("tests/test_suite.py")
        assert "staged pending write" in staged_read
        assert "def test_b():" in staged_read
    finally:
        clear_pending_writes()


def test_build_review_payload_collapses_duplicate_file_entries(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    app_test = tests_dir / "test_app.py"
    other_test = tests_dir / "test_other.py"

    v1 = "def test_one():\n    assert True\n"
    v2 = "def test_one():\n    assert True\n\ndef test_two():\n    assert 2 == 2\n"
    pending = [
        {"file_path": str(app_test), "content": v1, "diff": [], "is_new_file": True},
        {"file_path": str(app_test), "content": v1, "diff": [], "is_new_file": True},
        {"file_path": str(other_test), "content": "def test_other():\n    pass\n", "diff": [], "is_new_file": True},
        {"file_path": str(app_test), "content": v2, "diff": [], "is_new_file": True},
    ]

    payload = build_review_payload(pending, project_root=tmp_path)
    assert payload["totalFiles"] == 2
    assert [f["relPath"] for f in payload["files"]] == ["tests/test_app.py", "tests/test_other.py"]
    assert [f["index"] for f in payload["files"]] == [0, 1]
    assert payload["files"][0]["additions"] == 5
