"""
Interactive local PR-style diff review studio and batch write applier.

Zero external dependencies: uses Python stdlib ``difflib``, ``http.server``,
``secrets``, and ``webbrowser`` to serve a loopback-only (127.0.0.1) PR review
page, falling back cleanly to terminal previews in headless environments.
"""

from __future__ import annotations

import difflib
import html as _html
import json
import os
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit

from rich.prompt import Prompt

from ..core.agents.tools import (
    clear_pending_writes,
    dedupe_pending_writes,
    get_pending_writes,
    replace_pending_writes,
    write_file_impl,
)
from ..core.agents.verify_gate import compute_file_risk, external_dependents_for_file
from ..core.index_sync import sync_written_files
from .diff_review_template import render_diff_review_html
from .ui_helpers import group_pending_writes_by_root_dir, show_diff_panel

__all__ = [
    "apply_pending_write_batches",
    "build_review_payload",
    "render_diff_review_html",
    "run_interactive_diff_review",
]


def _escape(text: str) -> str:
    return _html.escape(text, quote=False)


def _intraline_pair(old_line: str, new_line: str) -> tuple[str, str]:
    """Highlight character-level spans inside a paired deletion/addition line."""
    if len(old_line) > 500 or len(new_line) > 500:
        return _escape(old_line), _escape(new_line)

    matcher = difflib.SequenceMatcher(None, old_line, new_line)
    if matcher.quick_ratio() < 0.42:
        return _escape(old_line), _escape(new_line)

    old_parts: list[str] = []
    new_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        o_seg = _escape(old_line[i1:i2])
        n_seg = _escape(new_line[j1:j2])
        if tag == "equal":
            old_parts.append(o_seg)
            new_parts.append(n_seg)
        elif tag == "delete":
            old_parts.append(f'<mark class="hl-del">{o_seg}</mark>')
        elif tag == "insert":
            new_parts.append(f'<mark class="hl-add">{n_seg}</mark>')
        elif tag == "replace":
            old_parts.append(f'<mark class="hl-del">{o_seg}</mark>')
            new_parts.append(f'<mark class="hl-add">{n_seg}</mark>')
    return "".join(old_parts), "".join(new_parts)


def _build_file_chunks(
    old_text: str,
    new_text: str,
    is_new_file: bool,
    context: int = 3,
) -> tuple[list[dict], int, int]:
    """Build structured diff chunks (``hunk`` and collapsible ``skip`` blocks)."""
    old_lines = [] if is_new_file else old_text.splitlines()
    new_lines = new_text.splitlines()

    if is_new_file:
        rows = [
            {"type": "add", "old_no": None, "new_no": idx, "html": _escape(line)}
            for idx, line in enumerate(new_lines, start=1)
        ]
        return (
            [{"kind": "hunk", "header": f"@@ -0,0 +1,{len(new_lines)} @@ new file", "rows": rows}],
            len(new_lines),
            0,
        )

    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    grouped = list(sm.get_grouped_opcodes(n=context))
    if not grouped:
        return [], 0, 0

    def _ctx_rows(lines_slice: list[str], o_start: int, n_start: int) -> list[dict]:
        return [
            {"type": "ctx", "old_no": o_start + k + 1, "new_no": n_start + k + 1, "html": _escape(ln)}
            for k, ln in enumerate(lines_slice)
        ]

    chunks: list[dict] = []
    additions = deletions = prev_old_end = prev_new_end = 0

    for group in grouped:
        first_i1, first_j1 = group[0][1], group[0][3]
        if first_i1 > prev_old_end:
            skipped_rows = _ctx_rows(old_lines[prev_old_end:first_i1], prev_old_end, prev_new_end)
            chunks.append({"kind": "skip", "count": len(skipped_rows), "rows": skipped_rows})

        last_i2, last_j2 = group[-1][2], group[-1][4]
        header = f"@@ -{first_i1 + 1},{max(0, last_i2 - first_i1)} +{first_j1 + 1},{max(0, last_j2 - first_j1)} @@"
        rows: list[dict] = []

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                rows.extend(_ctx_rows(old_lines[i1:i2], i1, j1))
            elif tag == "delete":
                deletions += i2 - i1
                for off in range(i2 - i1):
                    rows.append({"type": "del", "old_no": i1 + off + 1, "new_no": None, "html": _escape(old_lines[i1 + off])})
            elif tag == "insert":
                additions += j2 - j1
                for off in range(j2 - j1):
                    rows.append({"type": "add", "old_no": None, "new_no": j1 + off + 1, "html": _escape(new_lines[j1 + off])})
            elif tag == "replace":
                del_slice, add_slice = old_lines[i1:i2], new_lines[j1:j2]
                deletions += len(del_slice)
                additions += len(add_slice)
                paired = min(len(del_slice), len(add_slice))
                pairs = [_intraline_pair(del_slice[p], add_slice[p]) for p in range(paired)]
                del_htmls = [p[0] for p in pairs] + [_escape(ln) for ln in del_slice[paired:]]
                add_htmls = [p[1] for p in pairs] + [_escape(ln) for ln in add_slice[paired:]]
                for idx_d, h_str in enumerate(del_htmls):
                    rows.append({"type": "del", "old_no": i1 + idx_d + 1, "new_no": None, "html": h_str})
                for idx_a, h_str in enumerate(add_htmls):
                    rows.append({"type": "add", "old_no": None, "new_no": j1 + idx_a + 1, "html": h_str})

        chunks.append({"kind": "hunk", "header": header, "rows": rows})
        prev_old_end, prev_new_end = last_i2, last_j2

    if prev_old_end < len(old_lines):
        tail_rows = _ctx_rows(old_lines[prev_old_end:], prev_old_end, prev_new_end)
        chunks.append({"kind": "skip", "count": len(tail_rows), "rows": tail_rows})

    return chunks, additions, deletions


def _file_blast_dependents(graph: Any, rel_posix: str, project_root: Path, max_files: int = 8) -> list[dict]:
    """Extract downstream dependent files for ``rel_posix`` from ``CodeGraph``."""
    return external_dependents_for_file(graph, rel_posix, project_root, max_files=max_files)


def build_review_payload(
    pending_writes: list[dict],
    project_root: Path,
    graph: Any = None,
) -> dict:
    """Build JSON-serializable review payload for all proposed file changes."""
    pending_writes = dedupe_pending_writes(pending_writes)
    resolved_root = project_root.resolve()
    files_payload: list[dict] = []
    total_add = 0
    total_del = 0

    for idx, pw in enumerate(pending_writes):
        abs_path = Path(pw["file_path"]).resolve()
        try:
            rel_path = abs_path.relative_to(resolved_root).as_posix()
        except ValueError:
            rel_path = abs_path.name

        is_new = bool(pw.get("is_new_file", not abs_path.exists()))
        old_text = ""
        if not is_new and abs_path.exists() and abs_path.is_file():
            try:
                old_text = abs_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                old_text = ""

        new_text = pw.get("content", "")
        chunks, add_cnt, del_cnt = _build_file_chunks(old_text, new_text, is_new_file=is_new)
        total_add += add_cnt
        total_del += del_cnt
        dependents = _file_blast_dependents(graph, rel_path, resolved_root)
        risk = compute_file_risk(rel_path, is_new, dependents)

        parts = rel_path.rsplit("/", 1)
        folder = parts[0] if len(parts) == 2 else ""
        files_payload.append({
            "index": idx,
            "relPath": rel_path,
            "folder": folder,
            "name": parts[-1],
            "isNew": is_new,
            "additions": add_cnt,
            "deletions": del_cnt,
            "dependents": dependents,
            "risk": risk,
            "chunks": chunks,
        })

    return {
        "projectName": resolved_root.name or "Repository",
        "totalFiles": len(files_payload),
        "totalAdditions": total_add,
        "totalDeletions": total_del,
        "files": files_payload,
    }


def _can_launch_browser_review(console: Any) -> bool:
    """Return True when interactive browser review is enabled and available."""
    mode = os.environ.get("CODETRACE_DIFF_MODE", "").strip().lower()
    if mode in {"terminal", "cli", "text", "0", "false"}:
        return False
    if mode in {"browser", "web", "pr", "1", "true"}:
        return True
    if not getattr(console, "is_terminal", False) or getattr(console, "is_dumb_terminal", False):
        return False
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("WSL_DISTRO_NAME")
    ):
        return False
    return True


def run_interactive_diff_review(
    console: Any,
    pending_writes: list[dict],
    project_root: Path,
    graph: Any = None,
    *,
    open_browser: bool = True,
    timeout_seconds: Optional[float] = None,
    ready_callback: Optional[Any] = None,
) -> Optional[set[int]]:
    """Serve the PR-style diff review studio on ``127.0.0.1:0`` and wait for submission."""
    pending_writes = dedupe_pending_writes(pending_writes)
    if not pending_writes:
        return set()
    if open_browser and not _can_launch_browser_review(console):
        return None

    token = secrets.token_urlsafe(24)
    payload = build_review_payload(pending_writes, project_root=project_root, graph=graph)
    html_bytes = render_diff_review_html(payload, csrf_token=token).encode("utf-8")

    decision_box: dict[str, Any] = {"approved": None}
    done_event = threading.Event()

    class _ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def finish(self) -> None:
            super().finish()
            if getattr(self, "_signal_done", False):
                done_event.set()

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/favicon.ico":
                self._send_bytes(204, "text/plain", b"")
                return
            req_tok = (parse_qs(parsed.query).get("token") or [""])[0]
            if not secrets.compare_digest(req_tok, token):
                self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden: invalid session token.")
                return
            self._send_bytes(200, "text/html; charset=utf-8", html_bytes)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length < 0 or length > 65_536:
                self._send_bytes(413, "application/json", b'{"error":"payload too large"}')
                return
            raw_body = self.rfile.read(length) if length > 0 else b""
            if urlsplit(self.path).path != "/submit":
                self._send_bytes(404, "application/json", b'{"error":"not found"}')
                return
            if not secrets.compare_digest(self.headers.get("X-CodeTrace-Token", ""), token):
                self._send_bytes(403, "application/json", b'{"error":"forbidden"}')
                return
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_bytes(400, "application/json", b'{"error":"invalid json"}')
                return

            raw_indices = body.get("approved", [])
            if not isinstance(raw_indices, list):
                self._send_bytes(400, "application/json", b'{"error":"approved must be list"}')
                return

            valid_max = len(pending_writes)
            approved_set = {
                idx
                for idx in raw_indices
                if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < valid_max
            }
            decision_box["approved"] = approved_set
            resp = json.dumps({"ok": True, "approvedCount": len(approved_set)}).encode("utf-8")
            self._send_bytes(200, "application/json", resp)
            self._signal_done = True

    try:
        server = HTTPServer(("127.0.0.1", 0), _ReviewHandler)
    except OSError:
        return None

    url = f"http://127.0.0.1:{server.server_address[1]}/?token={token}"
    serve_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    serve_thread.start()

    try:
        if open_browser:
            try:
                launched = bool(webbrowser.open(url, new=2))
            except Exception:
                launched = False
            if not launched:
                server.shutdown()
                return None

            from rich.panel import Panel

            console.print(
                Panel(
                    f"[bold dark_orange]⚡ Patch Review Studio opened in your browser[/bold dark_orange]\n"
                    f"[dim]Review +/- diffs, inspect blast radius, toggle files, and click "
                    f"[bold white]Apply Approved[/bold white] (or press Ctrl+C to cancel).[/dim]\n"
                    f"[cyan]{url}[/cyan]",
                    title=(
                        f"[bold cyan]{len(pending_writes)} Proposed File(s)[/bold cyan] "
                        f"[green]+{payload['totalAdditions']}[/green] "
                        f"[red]-{payload['totalDeletions']}[/red]"
                    ),
                    border_style="dark_orange",
                    padding=(0, 1),
                )
            )

        if callable(ready_callback):
            ready_callback(url, token)

        if timeout_seconds is None:
            while not done_event.wait(timeout=0.25):
                pass
        else:
            deadline = time.monotonic() + max(0.0, float(timeout_seconds))
            while not done_event.wait(timeout=min(0.25, max(0.0, deadline - time.monotonic()))):
                if time.monotonic() >= deadline:
                    break
        return set() if decision_box["approved"] is None else decision_box["approved"]
    except KeyboardInterrupt:
        console.print("\n[yellow]Diff review cancelled — no files were modified.[/yellow]")
        return set()
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass


def apply_pending_write_batches(
    console: Any,
    target_dir: Path,
    graph: Any,
    vector_store: Any,
) -> None:
    """Present queued edits via the interactive PR review studio (with terminal fallback)."""
    pending_writes = dedupe_pending_writes(get_pending_writes())
    if not pending_writes:
        return

    project_root_str = str(target_dir.resolve())
    approved_indices = run_interactive_diff_review(
        console,
        pending_writes,
        project_root=target_dir,
        graph=graph,
    )
    if approved_indices is not None:
        total_changed = total_skipped = total_failed = 0
        written_paths: list[Path] = []
        for idx, pw in enumerate(pending_writes):
            if idx in approved_indices:
                result = write_file_impl(
                    pw["file_path"],
                    pw["content"],
                    project_root=project_root_str,
                    sync_index=False,
                )
                if result.startswith("Successfully wrote"):
                    total_changed += 1
                    written_paths.append(Path(pw["file_path"]).resolve())
                    console.print(f"  [bold green]✓ {result}[/bold green]")
                else:
                    total_failed += 1
                    console.print(f"  [bold red]✗ {result}[/bold red]")
            else:
                total_skipped += 1
                console.print(f"  [dim]✗ Skipped: {Path(pw['file_path']).name}[/dim]")

        if written_paths:
            sync_written_files(
                written_paths,
                project_root=project_root_str,
                graph=graph,
                vector_store=vector_store,
                background=True,
            )
        clear_pending_writes()
        console.print(
            f"[bold cyan]Edit summary:[/bold cyan] "
            f"changed={total_changed}, skipped={total_skipped}, failed={total_failed}"
        )
        return

    batches = group_pending_writes_by_root_dir(pending_writes)
    console.print(
        f"\n[bold yellow]⚡ {len(pending_writes)} proposed change(s) "
        f"across {len(batches)} batch(es):[/bold yellow]"
    )
    total_changed = total_skipped = total_failed = 0
    remaining_batches: list[tuple[str, list[dict]]] = []

    for idx, (batch_name, batch_items) in enumerate(batches, start=1):
        console.print(
            f"\n[bold cyan]Batch {idx}/{len(batches)}[/bold cyan] "
            f"[dim]({batch_name}, {len(batch_items)} file(s))[/dim]"
        )
        batch_changed = batch_skipped = batch_failed = 0
        batch_written_paths: list[Path] = []
        for pw in batch_items:
            if show_diff_panel(console, pw):
                result = write_file_impl(
                    pw["file_path"],
                    pw["content"],
                    project_root=project_root_str,
                    sync_index=False,
                )
                if result.startswith("Successfully wrote"):
                    batch_changed += 1
                    batch_written_paths.append(Path(pw["file_path"]).resolve())
                    console.print(f"  [bold green]✓ {result}[/bold green]")
                else:
                    batch_failed += 1
                    console.print(f"  [bold red]✗ {result}[/bold red]")
            else:
                batch_skipped += 1
                console.print(f"  [dim]✗ Skipped: {Path(pw['file_path']).name}[/dim]")

        if batch_written_paths:
            sync_written_files(
                batch_written_paths,
                project_root=project_root_str,
                graph=graph,
                vector_store=vector_store,
                background=True,
            )

        total_changed += batch_changed
        total_skipped += batch_skipped
        total_failed += batch_failed
        console.print(
            f"  [bold green]Batch {idx} complete:[/bold green] "
            f"changed={batch_changed}, skipped={batch_skipped}, failed={batch_failed}"
        )
        if idx < len(batches):
            next_batch = Prompt.ask(
                "  [bold yellow]Proceed to next batch now?[/bold yellow]",
                choices=["y", "n"],
                default="y",
            )
            if next_batch.lower() != "y":
                remaining_batches.extend(batches[idx:])
                break

    if remaining_batches:
        remaining = [pw for _, items in remaining_batches for pw in items]
        replace_pending_writes(remaining)
        next_batch_name = remaining_batches[0][0]
        console.print(
            f"\n[yellow]Paused batch processing.[/yellow] "
            f"[dim]Next batch queued: {next_batch_name} "
            f"({len(remaining_batches[0][1])} file(s)).[/dim]\n"
            f"[dim]{len(remaining)} pending change(s) kept for the next run.[/dim]"
        )
    else:
        clear_pending_writes()

    console.print(
        f"[bold cyan]Edit summary:[/bold cyan] "
        f"changed={total_changed}, skipped={total_skipped}, failed={total_failed}"
    )
