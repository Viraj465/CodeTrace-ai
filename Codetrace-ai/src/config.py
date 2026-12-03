"""Central runtime configuration dataclasses, paths, and config I/O."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from .config_io import write_private_json
from .constants import (
    CODETRACE_DIR_NAME,
    CONFIG_FILENAME,
    DEFAULT_COLLECTION_BGE,
    DEFAULT_COLLECTION_E5,
    DEFAULT_PERSIST_DIR,
    DEFAULT_QUERY_CONDITION_MODEL,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RETRIEVAL_ALIGN_MODEL,
    DEFAULT_RETRIEVAL_K,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    ENV_FILENAME,
    LOOPBACK_HOSTS,
    OFFLINE_ENV_VARS,
    PROVIDER_REGISTRY,
    QUIET_ENV_VARS,
    QUIET_LOGGERS,
    REPO_CACHE_SUBDIR,
)


def _default_embed_batch_size() -> int:
    from .core.system_info import get_system_info

    return get_system_info().embed_batch_size


@dataclass
class ModelTier:
    """Context window and token budget parameters resolved for a model."""

    name: str
    context_window: int
    soft_budget: int
    tool_result_cap: int
    max_output_tokens: int


@dataclass
class VectorStoreConfig:
    """Configuration for dual-encoder Chroma vector retrieval and reranking."""

    persist_dir: str = DEFAULT_PERSIST_DIR
    retrieval_align: str = DEFAULT_RETRIEVAL_ALIGN_MODEL
    query_condition: str = DEFAULT_QUERY_CONDITION_MODEL
    collection_bge: str = DEFAULT_COLLECTION_BGE
    collection_e5: str = DEFAULT_COLLECTION_E5
    retrieval_k: int = DEFAULT_RETRIEVAL_K
    top_k: int = DEFAULT_TOP_K
    rrf_k: int = DEFAULT_RRF_K
    embed_batch_size: int = field(default_factory=_default_embed_batch_size)
    use_reranker: bool = True
    reranker_model: str = DEFAULT_RERANKER_MODEL
    rerank_batch_size: int = DEFAULT_RERANK_BATCH_SIZE


@dataclass
class LLMConfig:
    """Typed representation of ~/.codetrace/config.json."""

    provider: str
    api_key: str = ""
    model_name: str = ""
    base_url: str = ""
    api_style: str = "openai"
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    default_context_window: Optional[int] = None
    default_max_output_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration fields cleanly for JSON persistence."""
        data: Dict[str, Any] = {
            "provider": self.provider,
            "api_key": self.api_key,
            "model_name": self.model_name,
            "base_url": self.base_url,
            "api_style": self.api_style,
        }
        if self.context_window is not None:
            data["context_window"] = self.context_window
        if self.max_output_tokens is not None:
            data["max_output_tokens"] = self.max_output_tokens
        if self.default_context_window is not None:
            data["default_context_window"] = self.default_context_window
        if self.default_max_output_tokens is not None:
            data["default_max_output_tokens"] = self.default_max_output_tokens
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMConfig":
        """Build an LLMConfig instance from a raw config dictionary."""
        provider = str(data.get("provider", "")).lower().strip()
        spec = PROVIDER_REGISTRY.get(provider, {})
        default_style = spec.get("api_style", "openai")
        return cls(
            provider=provider,
            api_key=str(data.get("api_key", "") or ""),
            model_name=str(data.get("model_name", "") or spec.get("default_model", "")),
            base_url=str(data.get("base_url", "") or spec.get("base_url", "")),
            api_style=str(data.get("api_style", default_style) or default_style),
            context_window=data.get("context_window"),
            max_output_tokens=data.get("max_output_tokens"),
            default_context_window=data.get("default_context_window"),
            default_max_output_tokens=data.get("default_max_output_tokens"),
        )


def get_user_codetrace_dir() -> Path:
    """Return the user's global ``~/.codetrace`` directory dynamically."""
    return Path.home() / CODETRACE_DIR_NAME


def get_user_config_path() -> Path:
    """Return the path to the global ``~/.codetrace/config.json`` dynamically."""
    return get_user_codetrace_dir() / CONFIG_FILENAME


def get_user_env_path() -> Path:
    """Return the path to the global ``~/.codetrace/.env`` file dynamically."""
    return get_user_codetrace_dir() / ENV_FILENAME


def get_repo_cache_root() -> Path:
    """Return the global repository cache root ``~/.codetrace/repos`` dynamically."""
    return get_user_codetrace_dir() / REPO_CACHE_SUBDIR


def get_project_db_dir(project_root: Path) -> Path:
    """Return the project-local ``<project_root>/.codetrace`` directory."""
    return Path(project_root) / CODETRACE_DIR_NAME


def load_user_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read and parse JSON configuration from ``config_path`` or user default."""
    target = config_path or get_user_config_path()
    if not target.exists():
        raise ValueError("LLM not configured. Run 'codetrace config' first.")
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def save_user_config(data: Dict[str, Any], config_path: Optional[Path] = None) -> Path:
    """Persist user configuration privately using 0600 permissions."""
    target = config_path or get_user_config_path()
    write_private_json(target, data)
    return target


def load_user_dotenv() -> None:
    """Load ``~/.codetrace/.env`` if present without overriding existing env vars."""
    env_path = get_user_env_path()
    if env_path.is_file():
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token


def configure_quiet_runtime() -> None:
    """Apply environment variables and logger levels to keep CLI and MCP stdio clean."""
    for key, val in QUIET_ENV_VARS.items():
        os.environ.setdefault(key, val)
    for logger_name, level in QUIET_LOGGERS:
        logging.getLogger(logger_name).setLevel(level)


def apply_offline_env() -> None:
    """Apply strict offline environment variables to os.environ."""
    for key, val in OFFLINE_ENV_VARS.items():
        os.environ[key] = val


def check_local_ollama_only(config: Dict[str, Any]) -> tuple[bool, str]:
    """Validate that an offline-mode config points strictly to local Ollama."""
    provider = str(config.get("provider", "")).lower()
    if provider != "ollama":
        return (
            False,
            f"Offline mode blocked: provider is '{provider or 'unset'}' (cloud API).\n"
            "  Switch to local Ollama first with: codetrace init --llm ollama --model <model>",
        )
    base_url = (config.get("base_url") or PROVIDER_REGISTRY["ollama"]["base_url"]).strip()
    host = (urlsplit(base_url).hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        return (
            False,
            f"Offline mode blocked: Ollama base_url points to remote host '{host}' ({base_url}).\n"
            "  Only localhost / 127.0.0.1 is allowed in --offline mode.",
        )
    return True, ""
