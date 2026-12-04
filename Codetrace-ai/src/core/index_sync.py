"""
Unified project indexing & Two-Tier Zero-Stall write synchronization.

Tier 1 (foreground, <5ms): updates SyncManager snapshots/hashes and swaps
the edited file's nodes/edges in CodeGraph RAM so read_file,
get_symbol_relations, and analyze_impact see edits immediately.

Tier 2 (background daemon worker): coalesces rapid writes, computes heavy
BGE/E5 embeddings, upserts ChromaDB, flushes delta rows to graph_metadata.db,
and refreshes the index manifest without stalling the CLI or MCP caller.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

from ..backend.vector_store import VectorStore
from ..ignore import _is_always_ignored, _is_always_ignored_file
from .database.sync_manager import SyncManager
from .graph.builder import CodeGraph
from .graph.orchestrator import GraphOrchestrator

logger = logging.getLogger(__name__)

_BG_QUEUE: queue.Queue = queue.Queue()
_BG_IDLE = threading.Event()
_BG_IDLE.set()
_BG_START_LOCK = threading.Lock()
_BG_WORKER_STARTED = False
_VECTOR_LOCK = threading.Lock()


def collect_source_files(root: Path, graph: Optional[CodeGraph] = None) -> list[Path]:
    """
    Collect every non-ignored file under ``root``, pruning ALWAYS_IGNORE_DIRS
    during os.walk and applying ``.gitignore`` + secret-file rules afterward.
    """
    all_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not _is_always_ignored(d)]
        for filename in filenames:
            if _is_always_ignored_file(filename):
                continue
            all_files.append(Path(dirpath) / filename)

    active_graph = graph if graph is not None else CodeGraph()
    return active_graph.filter_paths(all_files, repo_root=root)


def index_project_directory(
    target_dir: Path,
    sync_manager: SyncManager,
    orchestrator: GraphOrchestrator,
    vector_store: Optional[VectorStore],
    progress_advance: Optional[Callable[[int], None]] = None,
    set_total: Optional[Callable[[int], None]] = None,
) -> dict[str, Any]:
    """
    Perform incremental SHA-256 delta indexing for ``target_dir``.
    Shared by both ``codetrace init`` and ``codetrace index``.
    """
    raw_files = collect_source_files(target_dir, graph=orchestrator.graph)
    all_files = [str(p) for p in raw_files]
    supported_files = [f for f, _ in orchestrator.iter_supported_files(all_files)]
    supported_set = set(supported_files)

    changed_all_file_pairs = sync_manager.get_changed_files(all_files)
    changed_supported_file_pairs = [
        (fp, h) for fp, h in changed_all_file_pairs if fp in supported_set
    ]
    deleted_files = sync_manager.get_deleted_files(all_files)

    if not changed_all_file_pairs and not deleted_files:
        sync_manager.update_index_manifest(
            target_dir,
            sync_manager.get_all_tracked_file_hashes(),
            supported_file_count=len(supported_files),
        )
        return {
            "supported_count": len(supported_files),
            "changed_all_count": 0,
            "changed_supported_count": 0,
            "deleted_count": 0,
            "failed_files": set(),
            "elapsed": 0.0,
            "up_to_date": True,
        }

    if deleted_files:
        deleted_supported = [
            df for df, _ in orchestrator.iter_supported_files(deleted_files)
        ]
        if deleted_supported:
            orchestrator.graph.prune_files(deleted_supported)
            if vector_store:
                vector_store.delete_by_file(deleted_supported)
        sync_manager.remove_files_batch(deleted_files)

    if changed_all_file_pairs:
        sync_manager.upsert_file_snapshots_from_disk_batch(changed_all_file_pairs)

    failed_files: set[str] = set()
    elapsed = 0.0

    if changed_supported_file_pairs:
        start_time = time.time()
        changed_supported_files = [fp for fp, _ in changed_supported_file_pairs]
        if vector_store:
            vector_store.delete_by_file(changed_supported_files)
        inbound_edges = orchestrator.graph.prune_files(changed_supported_files)

        if set_total is not None:
            set_total(len(changed_supported_file_pairs))

        max_workers = max(4, os.cpu_count() or 4)
        all_symbols: list[tuple[str, dict]] = []
        all_calls: list[tuple[str, dict]] = []
        all_vs_ids: list[str] = []
        all_vs_contents: list[str] = []
        all_vs_metadatas: list[dict] = []

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(orchestrator.extract_from_file, fp): fp
                for fp, _ in changed_supported_file_pairs
            }
            for fut in as_completed(futures):
                fp = futures[fut]
                try:
                    result = fut.result()
                    all_symbols.extend((fp, s) for s in result["symbols"])
                    all_calls.extend((fp, c) for c in result["calls"])
                    for v in result["vs_data"]:
                        all_vs_ids.append(v["id"])
                        all_vs_contents.append(v["content"])
                        all_vs_metadatas.append(v["metadata"])
                    if progress_advance is not None:
                        progress_advance(1)
                except Exception as exc:
                    logger.error("Failed to parse %s: %s", fp, exc)
                    failed_files.add(fp)

        nodes_batch, edges_batch = orchestrator.build_batch(all_symbols, all_calls)
        ownership_batch = orchestrator.build_ownership_batch(all_symbols)
        orchestrator.graph.add_nodes_batch(nodes_batch)
        orchestrator.graph.add_edges_batch(edges_batch)
        orchestrator.graph.add_ownership_batch(ownership_batch)
        orchestrator.graph.restore_inbound_edges(inbound_edges)

        if vector_store and all_vs_ids:
            vector_store.add_symbols_batch(all_vs_ids, all_vs_contents, all_vs_metadatas)

        orchestrator.graph.persist_to_db()
        elapsed = time.time() - start_time

    sync_manager.mark_files_synced_batch(
        [(fp, h) for fp, h in changed_all_file_pairs if fp not in failed_files]
    )
    sync_manager.update_index_manifest(
        target_dir,
        sync_manager.get_all_tracked_file_hashes(),
        supported_file_count=len(supported_files),
    )

    return {
        "supported_count": len(supported_files),
        "changed_all_count": len(changed_all_file_pairs),
        "changed_supported_count": len(changed_supported_file_pairs),
        "deleted_count": len(deleted_files),
        "failed_files": failed_files,
        "elapsed": elapsed,
        "up_to_date": False,
    }


# Two-Tier Background Sync for post-edit updates


def _run_heavy_job_batch(jobs: list[dict[str, Any]]) -> None:
    """Coalesce queued post-edit jobs and flush DB deltas + vector embeddings."""
    by_db_dir: dict[str, dict[str, Any]] = {}
    for job in jobs:
        key = str(job["db_dir"])
        entry = by_db_dir.setdefault(
            key,
            {
                "root_resolved": job["root_resolved"],
                "db_dir": job["db_dir"],
                "graph": job["graph"],
                "vector_store": job["vector_store"],
                "removed_node_ids": set(),
                "files": {},  # stored_key -> parsed_dict | None
                "need_standalone_graph": False,
            },
        )
        if job["graph"] is not None:
            entry["graph"] = job["graph"]
        if job["vector_store"] is not None:
            entry["vector_store"] = job["vector_store"]
        if job.get("need_standalone_graph"):
            entry["need_standalone_graph"] = True
        entry["removed_node_ids"].update(job.get("removed_node_ids") or ())
        for fp, parsed in job.get("parsed_by_file", {}).items():
            entry["files"][fp] = parsed

    for entry in by_db_dir.values():
        db_dir: Path = entry["db_dir"]
        root_resolved: Path = entry["root_resolved"]
        graph: Optional[CodeGraph] = entry["graph"]
        vector_store: Optional[VectorStore] = entry["vector_store"]
        supported_keys = list(entry["files"].keys())

        try:
            if supported_keys:
                if graph is not None:
                    graph.persist_files_delta_to_db(
                        supported_keys, list(entry["removed_node_ids"])
                    )
                elif entry["need_standalone_graph"] and (db_dir / "graph_metadata.db").exists():
                    standalone = CodeGraph(db_dir=db_dir)
                    orch = GraphOrchestrator()
                    orch.graph = standalone
                    inbound = standalone.prune_files(supported_keys)
                    all_symbols: list[tuple[str, dict]] = []
                    all_calls: list[tuple[str, dict]] = []
                    for fp, res in entry["files"].items():
                        all_symbols.extend((fp, s) for s in res["symbols"])
                        all_calls.extend((fp, c) for c in res["calls"])
                    nodes_b, edges_b = orch.build_batch(all_symbols, all_calls)
                    own_b = orch.build_ownership_batch(all_symbols)
                    standalone.add_nodes_batch(nodes_b)
                    standalone.add_edges_batch(edges_b)
                    standalone.add_ownership_batch(own_b)
                    standalone.restore_inbound_edges(inbound)
                    standalone.persist_to_db()

                if vector_store is not None:
                    vs_ids: list[str] = []
                    vs_contents: list[str] = []
                    vs_metas: list[dict] = []
                    for res in entry["files"].values():
                        for v in res["vs_data"]:
                            vs_ids.append(v["id"])
                            vs_contents.append(v["content"])
                            vs_metas.append(v["metadata"])
                    with _VECTOR_LOCK:
                        vector_store.delete_by_file(supported_keys)
                        if vs_ids:
                            vector_store.add_symbols_batch(vs_ids, vs_contents, vs_metas)

            sync = SyncManager(db_dir=str(db_dir))
            orch = GraphOrchestrator()
            all_tracked = sync.get_all_tracked_file_hashes()
            supported_total = sum(
                1 for _ in orch.iter_supported_files([fp for fp, _ in all_tracked])
            )
            sync.update_index_manifest(
                root_resolved, all_tracked, supported_file_count=supported_total
            )
        except Exception as exc:
            logger.warning("Background index sync failed for %s: %s", db_dir, exc)


def _bg_sync_loop() -> None:
    while True:
        first = _BG_QUEUE.get()
        batch = [first]
        while True:
            try:
                batch.append(_BG_QUEUE.get_nowait())
            except queue.Empty:
                break
        try:
            _run_heavy_job_batch(batch)
        finally:
            for _ in batch:
                _BG_QUEUE.task_done()
            if _BG_QUEUE.empty():
                _BG_IDLE.set()


def _ensure_bg_worker() -> None:
    global _BG_WORKER_STARTED
    with _BG_START_LOCK:
        if _BG_WORKER_STARTED:
            return
        t = threading.Thread(target=_bg_sync_loop, name="codetrace-bg-sync", daemon=True)
        t.start()
        atexit.register(flush_background_sync)
        _BG_WORKER_STARTED = True


def wait_for_background_sync(timeout: float = 10.0) -> bool:
    """Wait until queued background embedding/SQLite sync jobs finish."""
    return _BG_IDLE.wait(timeout=timeout)


def flush_background_sync(timeout: float = 10.0) -> bool:
    """Alias for draining pending background sync jobs cleanly (tests / shutdown)."""
    return _BG_IDLE.wait(timeout=timeout)


def sync_written_files(
    written_paths: list[Path],
    project_root: str | Path | None = None,
    graph: Optional[CodeGraph] = None,
    vector_store: Optional[VectorStore] = None,
    background: bool = True,
) -> None:
    """
    Refresh SyncManager, CodeGraph, and VectorStore for files written to disk.

    Tier 1 runs synchronously (<5ms) so read_file_impl, get_symbol_relations_impl,
    and analyze_impact_impl reflect edits immediately.
    Tier 2 runs in a coalesced background worker when ``background=True`` (default)
    so heavy transformer embeddings never stall CLI or MCP responses.
    """
    if not written_paths:
        return

    root_resolved = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    db_dir = root_resolved / ".codetrace"
    if not db_dir.exists():
        return

    sync = SyncManager(db_dir=str(db_dir))
    orch = GraphOrchestrator()
    if graph is not None:
        orch.graph = graph

    active_graph = graph if graph is not None else orch.graph
    kept_paths = set(active_graph.filter_paths(written_paths, repo_root=root_resolved))
    if not kept_paths:
        return

    keyed_pairs: list[tuple[str, str]] = []
    disk_by_key: dict[str, Path] = {}
    for p in written_paths:
        if p not in kept_paths:
            continue
        try:
            rel_str = str(p.relative_to(root_resolved))
        except ValueError:
            rel_str = p.name
        existing = sync.get_file_snapshot(str(p)) or sync.get_file_snapshot(rel_str)
        stored_key = existing["filepath"] if existing else str(p)
        disk_hash = sync._compute_file_hash(p)
        if not disk_hash:
            continue
        keyed_pairs.append((stored_key, disk_hash))
        disk_by_key[stored_key] = p

    if not keyed_pairs:
        return

    # Tier 1a: immediate snapshot + hash update (read_file_impl is fresh immediately).
    sync.upsert_file_snapshots_from_disk_batch(keyed_pairs, base_dir=root_resolved)
    sync.mark_files_synced_batch(keyed_pairs)

    # Tier 1b: parse supported code files & swap in CodeGraph RAM in <5ms.
    supported_keys = [
        fp for fp, _ in orch.iter_supported_files([k for k, _ in keyed_pairs])
    ]
    parsed_by_file: dict[str, dict] = {}
    removed_node_ids: list[str] = []

    if supported_keys:
        all_symbols: list[tuple[str, dict]] = []
        all_calls: list[tuple[str, dict]] = []
        for fp in supported_keys:
            try:
                disk_path = disk_by_key[fp]
                res = orch.extract_from_file(str(disk_path))
                if fp != str(disk_path):
                    for v in res["vs_data"]:
                        sym_tail = v["id"].rsplit(":", 1)[-1]
                        v["id"] = f"{fp}:{sym_tail}"
                        v["metadata"]["file_path"] = fp
                parsed_by_file[fp] = res
                all_symbols.extend((fp, s) for s in res["symbols"])
                all_calls.extend((fp, c) for c in res["calls"])
            except Exception as exc:
                logger.warning("Fast parse skipped for %s: %s", fp, exc)

        if parsed_by_file and graph is not None:
            nodes_batch, edges_batch = orch.build_batch(all_symbols, all_calls)
            ownership_batch = orch.build_ownership_batch(all_symbols)
            removed_node_ids = graph.replace_files_in_memory(
                list(parsed_by_file.keys()),
                nodes_batch,
                edges_batch,
                ownership_batch,
            )

    job = {
        "root_resolved": root_resolved,
        "db_dir": db_dir,
        "graph": graph,
        "vector_store": vector_store,
        "parsed_by_file": parsed_by_file,
        "removed_node_ids": removed_node_ids,
        "need_standalone_graph": graph is None and bool(parsed_by_file),
    }

    if not background:
        _run_heavy_job_batch([job])
        return

    _ensure_bg_worker()
    _BG_IDLE.clear()
    _BG_QUEUE.put(job)
