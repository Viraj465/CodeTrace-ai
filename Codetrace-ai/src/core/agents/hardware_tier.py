"""Model tier resolution, Ollama context probing, and GPU VRAM safety bounds."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import time
from urllib.parse import urlsplit

import httpx

from ...config import ModelTier
from ...constants import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_OLLAMA_CONTEXT,
    DEFAULT_OLLAMA_MIN_CTX,
    TIER_CACHE_TTL_SECONDS,
)
from ..subprocess_utils import resolve_system_binary, safe_subprocess_env

logger = logging.getLogger(__name__)

# Cache of resolved tiers, keyed by (model name, ollama base url, ...) so the
# same model name pointed at different endpoints doesn't collide (all sizes in tokens).
_tier_cache: dict[
    tuple[str, str | None, int | None, int | None, int | None],
    tuple[ModelTier, float],
] = {}
_CACHE_TTL = TIER_CACHE_TTL_SECONDS


def _validated_ollama_root(base_url: str) -> str | None:
    root = (base_url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    parsed = urlsplit(root)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return root


def get_ollama_context(model_name: str, base_url: str = "http://localhost:11434") -> int | None:
    # The config stores the OpenAI-compatible URL (.../v1), but /api/show is a
    # native Ollama endpoint that does NOT live under /v1.
    root = _validated_ollama_root(base_url)
    if not root:
        return None
    try:
        resp = httpx.post(f"{root}/api/show", json={"name": model_name}, timeout=3)
        resp.raise_for_status()
        data = resp.json()
        info = data.get("model_info", {})
        for key, val in info.items():
            if key.endswith("context_length"):
                return int(val)
    except Exception:
        return None
    return None


def _get_litellm():
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
    import litellm

    litellm.suppress_debug_info = True
    return litellm


def get_static_model_info(model_name: str) -> dict | None:
    try:
        info = _get_litellm().get_model_info(model_name)
        max_input_tokens = info.get("max_input_tokens") or info.get("max_tokens")
        max_output_tokens = info.get("max_output_tokens")
        logger.debug(
            "%s model limits: input_tokens=%s, output_tokens=%s",
            model_name,
            max_input_tokens,
            max_output_tokens,
        )
        return {
            "context_window": max_input_tokens,
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
        }
    except Exception:
        return None


def _tier_from_context_window(context_window: int, max_output_tokens: int | None) -> ModelTier:
    if context_window >= 100_000:
        name, soft_ratio, cap = "tier3", 0.60, 8_000
    elif context_window >= 32_000:
        name, soft_ratio, cap = "tier2", 0.65, 4_000
    else:
        name, soft_ratio, cap = "tier1", 0.55, 2_000
    return ModelTier(
        name=name,
        context_window=context_window,
        soft_budget=int(context_window * soft_ratio),
        tool_result_cap=min(cap, context_window // 4),
        max_output_tokens=max_output_tokens or min(8192, context_window // 8),
    )


def resolve_tier(
    model_name: str,
    ollama_base_url: str | None = None,
    default_context_window: int | None = None,
    context_window_override: int | None = None,
    max_output_tokens_override: int | None = None,
) -> ModelTier:
    """Resolve the active :class:`ModelTier` for a cloud or local Ollama model."""
    if ollama_base_url:
        default_context_window = None
        context_window_override = None
        max_output_tokens_override = None
    cache_key = (
        model_name,
        ollama_base_url,
        default_context_window,
        context_window_override,
        max_output_tokens_override,
    )
    logger.debug("resolve_tier cache_key=%r", cache_key)

    cached = _tier_cache.get(cache_key)
    if cached and (time.time() - cached[1]) < _CACHE_TTL:
        return cached[0]

    context_window = context_window_override
    max_output = max_output_tokens_override

    if context_window is None and ollama_base_url:
        context_window = get_ollama_context(model_name, ollama_base_url)

    if context_window is None:
        static = get_static_model_info(model_name)
        if static:
            context_window = static.get("context_window")
            max_output = max_output_tokens_override or static.get("max_output_tokens")

    if context_window is None:
        if ollama_base_url is None:
            context_window = default_context_window or DEFAULT_CONTEXT_WINDOW
            logger.info(
                "Unknown cloud model '%s' — using configured default window %d",
                model_name,
                context_window,
            )
        else:
            logger.warning(
                "Unknown Ollama model '%s' — using conservative 8K fallback. "
                "Run 'codetrace set-ctx <N>' to configure Ollama num_ctx.",
                model_name,
            )
            context_window = DEFAULT_OLLAMA_CONTEXT

    tier = _tier_from_context_window(context_window, max_output)
    _tier_cache[cache_key] = (tier, time.time())
    return tier


def detect_gpu_memory_mb() -> tuple[str, int] | None:
    """
    Best-effort probe for (backend, total device memory in MB). Returns None
    when no supported accelerator is confidently detected.
    """
    nvidia_smi = resolve_system_binary("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4,
                env=safe_subprocess_env(),
            )
            if out.returncode == 0:
                vals = [int(x) for x in out.stdout.replace(",", " ").split() if x.strip().isdigit()]
                if vals:
                    return ("nvidia", max(vals))
        except Exception:
            pass

    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        sysctl_bin = resolve_system_binary("sysctl")
        if sysctl_bin:
            try:
                out = subprocess.run(
                    [sysctl_bin, "-n", "hw.memsize"],
                    capture_output=True, text=True, timeout=4,
                    env=safe_subprocess_env(),
                )
                s = out.stdout.strip()
                if out.returncode == 0 and s.isdigit():
                    return ("metal", int(s) // (1024 * 1024))
            except Exception:
                pass

    return None


def ollama_model_offloaded(model_name: str, base_url: str) -> bool | None:
    """Detect whether the loaded Ollama model spilled out of VRAM onto CPU."""
    root = _validated_ollama_root(base_url)
    if not root:
        return None
    try:
        resp = httpx.get(f"{root}/api/ps", timeout=3)
        resp.raise_for_status()
        for m in resp.json().get("models", []):
            name = m.get("name") or m.get("model") or ""
            if name == model_name or model_name in name or name in model_name:
                size = m.get("size") or 0
                size_vram = m.get("size_vram") or 0
                if size > 0:
                    return size_vram < int(size * 0.98)
        return None
    except Exception:
        return None


def _ctx_ceiling_for_vram(vram_mb: int) -> int:
    """Map device memory to a safe num_ctx ceiling leaving room for weights."""
    if vram_mb < 8_000:
        return 8_192
    if vram_mb < 12_000:
        return 16_384
    if vram_mb < 20_000:
        return 32_768
    if vram_mb < 32_000:
        return 65_536
    return 131_072


def recommended_num_ctx(model_window: int) -> tuple[int, str]:
    """Pick a hardware-safe num_ctx, clamped to the model's trained window."""
    detected = detect_gpu_memory_mb()
    if detected is None:
        ceiling = DEFAULT_OLLAMA_CONTEXT
        detail = "no supported GPU detected — conservative default"
    else:
        backend, vram_mb = detected
        ceiling = _ctx_ceiling_for_vram(vram_mb)
        detail = f"{backend} ~{vram_mb:,} MB"

    num_ctx = max(DEFAULT_OLLAMA_MIN_CTX, min(model_window, ceiling))
    return num_ctx, detail
