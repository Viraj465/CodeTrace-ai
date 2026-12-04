"""Tests for the Ollama manifest crawler and auto-boot locator."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import httpx
from rich.console import Console

from src.cli import config_helpers
from src.core import ollama_locator


def _write_fake_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schemaVersion": 2, "layers": [{"digest": "sha256:abc", "size": 1024}]}),
        encoding="utf-8",
    )


def test_crawl_locates_custom_manifest_folder_and_parses_models(tmp_path, monkeypatch):
    custom_store = tmp_path / "CustomDrive" / "ollamaModels"
    _write_fake_manifest(
        custom_store / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5-coder" / "7b-instruct"
    )
    _write_fake_manifest(
        custom_store / "manifests" / "hf.co" / "unsloth" / "Qwen3.5-9B-GGUF" / "Q3_K_M"
    )
    # Non-manifest file (e.g. Modelfile) must be ignored
    modelfile = custom_store / "ornith" / "Modelfile"
    modelfile.parent.mkdir(parents=True, exist_ok=True)
    modelfile.write_text("FROM llama3\n", encoding="utf-8")

    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    monkeypatch.setattr(ollama_locator, "_read_ollama_desktop_models_dir", lambda: None)
    monkeypatch.setattr(ollama_locator.Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))
    monkeypatch.setattr(ollama_locator, "_candidate_crawl_roots", lambda: [tmp_path])

    found_root = ollama_locator.locate_ollama_models_root()
    assert found_root == custom_store.resolve()

    models = ollama_locator.parse_models_from_manifests(found_root)
    assert models == [
        "hf.co/unsloth/Qwen3.5-9B-GGUF:Q3_K_M",
        "qwen2.5-coder:7b-instruct",
    ]


def test_desktop_sqlite_settings_locates_models_dir(tmp_path, monkeypatch):
    custom_store = tmp_path / "E_Drive" / "ollamaModels"
    _write_fake_manifest(
        custom_store / "manifests" / "registry.ollama.ai" / "library" / "nemotron-3-nano" / "4b"
    )

    ollama_app_dir = tmp_path / "AppData" / "Local" / "Ollama"
    ollama_app_dir.mkdir(parents=True)
    db_path = ollama_app_dir / "db.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE settings (id INTEGER PRIMARY KEY, models TEXT)")
    con.execute("INSERT INTO settings (id, models) VALUES (1, ?)", (str(custom_store),))
    con.commit()
    con.close()

    monkeypatch.setattr(ollama_locator.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))

    assert ollama_locator._read_ollama_desktop_models_dir() == custom_store.resolve()


def test_fetch_provider_models_crawls_and_boots_ollama_with_discovered_root(tmp_path, monkeypatch):
    custom_store = tmp_path / "ollamaModels"
    _write_fake_manifest(
        custom_store / "manifests" / "registry.ollama.ai" / "library" / "qwen3.5" / "4b"
    )

    boot_calls: list[Path | None] = []

    def fake_get(url, timeout=6.0, **kwargs):
        if not boot_calls:
            raise httpx.ConnectError("Connection refused")
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = lambda: None
        resp.json.return_value = {"models": [{"name": "qwen3.5:4b"}]}
        return resp

    def fake_boot(base_url="http://localhost:11434", models_root=None, timeout_s=8.0):
        boot_calls.append(models_root)
        return True, models_root

    monkeypatch.setattr(config_helpers.httpx, "get", fake_get)
    monkeypatch.setattr(config_helpers, "locate_ollama_models_root", lambda: custom_store)
    monkeypatch.setattr(config_helpers, "boot_local_ollama_with_manifests", fake_boot)

    models = config_helpers._fetch_provider_models("ollama", "", "http://localhost:11434/v1")
    assert models == ["qwen3.5:4b"]
    assert boot_calls == [custom_store]


def test_pick_model_prints_unable_to_locate_manifest_message_when_not_found(monkeypatch):
    monkeypatch.setattr(config_helpers, "_fetch_provider_models", lambda *a, **kw: [])
    monkeypatch.setattr(config_helpers.Prompt, "ask", lambda *a, **kw: "qwen3.5:4b")

    con = Console(record=True, width=120)
    chosen = config_helpers._pick_model("ollama", "", "http://localhost:11434", con)
    output = con.export_text()

    assert chosen == "qwen3.5:4b"
    assert "Unable to locate Ollama's manifest files" in output
    assert "please boot the Ollama server in the background" in output
