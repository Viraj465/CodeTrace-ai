"""Interactive provider configuration wizard, key helpers, and MCP facade re-exports."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import typer
from rich.panel import Panel
from rich.prompt import Prompt

from ..config import (
    apply_offline_env,
    get_user_codetrace_dir,
    get_user_config_path,
    save_user_config,
)
from ..constants import (
    API_KEY_PATTERNS as _API_KEY_PATTERNS,
    DEFAULT_PROVIDER_MODELS,
    KNOWN_MODEL_FAMILIES as _KNOWN_FAMILIES,
    LOOPBACK_HOSTS as _LOOPBACK_HOSTS,
    NON_CHAT_MODEL_PREFIXES as _NON_CHAT_PREFIXES,
    PROVIDER_BASE_URLS as _PROVIDER_BASE_URLS,
    PROVIDER_REGISTRY,
    SUPPORTED_PROVIDERS as _SUPPORTED_PROVIDERS,
)
from .mcp_registry import (
    discover_mcp_servers,
    register_mcp,
    sync_mcp_configs as _sync_mcp_configs_impl,
)
from ..core.ollama_locator import (
    UNABLE_TO_LOCATE_MANIFEST_MSG,
    boot_local_ollama_with_manifests,
    is_local_ollama_url,
    locate_ollama_models_root,
    parse_models_from_manifests,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_PROVIDER_MODELS",
    "Prompt",
    "discover_mcp_servers",
    "enable_offline_mode",
    "ensure_config",
    "httpx",
    "looks_like_api_key",
    "mask_key",
    "register_mcp",
    "run_setup_wizard",
    "setup_provider_from_flag",
    "sync_mcp_configs",
    "validate_http_url",
]


def enable_offline_mode() -> None:
    """Set environment variables for strict offline mode."""
    from rich.console import Console

    Console().print("[bold yellow]Offline Mode Activated - Telemetry and Network Calls Disabled[/bold yellow]")
    apply_offline_env()


def looks_like_api_key(text: str) -> bool:
    """Return True if input resembles a known provider API key."""
    text = text.strip()
    if " " in text:
        return False
    return any(pat.match(text) for pat in _API_KEY_PATTERNS)


def mask_key(key: str) -> str:
    """Mask an API key for terminal display."""
    if len(key) <= 10:
        return "*" * len(key)
    return key[:4] + "*" * (len(key) - 8) + key[-4:]


def setup_provider_from_flag(
    llm: str,
    model: str,
    config_path: Path,
    console,
    offline: bool = False,
) -> None:
    """Configure config.json from ``codetrace init --llm`` without leaving model_name empty."""
    provider = (llm or "").strip().lower()
    if provider not in _SUPPORTED_PROVIDERS:
        valid = ", ".join(sorted(_SUPPORTED_PROVIDERS))
        console.print(f"  [red]Unsupported provider '{llm}'. Choose from: {valid}[/red]")
        raise typer.Exit(1)

    if provider == "custom":
        console.print("  [dim]Custom provider needs an endpoint — starting setup.[/dim]\n")
        run_setup_wizard(config_path, console, is_reconfigure=False)
        return

    if provider == "ollama":
        base_url = PROVIDER_REGISTRY["ollama"]["base_url"]
        model_name = (model or "").strip()
        if not model_name:
            model_name = _pick_model("ollama", "", base_url, console)
        if not model_name:
            console.print("  [red]An Ollama model name is required (e.g. --model qwen2.5-coder).[/red]")
            raise typer.Exit(1)
        save_user_config(
            {"provider": "ollama", "api_key": "", "model_name": model_name, "base_url": base_url},
            config_path,
        )
        console.print(f"  [green]✓ Configured with ollama ({model_name})[/green]")
        return

    if offline:
        console.print(
            f"  [red]--offline mode requires local Ollama, not cloud provider '{provider}'.[/red]"
        )
        raise typer.Exit(1)

    api_key = Prompt.ask(f"  [cyan]Enter your {provider.upper()} API Key[/cyan]", password=True)
    model_name = (model or "").strip() or DEFAULT_PROVIDER_MODELS.get(provider, "")
    if not model_name:
        model_name = _pick_model(provider, api_key, _PROVIDER_BASE_URLS.get(provider, ""), console)
    save_user_config(
        {"provider": provider, "api_key": api_key, "model_name": model_name, "base_url": ""},
        config_path,
    )
    console.print(f"  [green]✓ Configured with {provider} ({model_name})[/green]")


def validate_http_url(url: str) -> str:
    """Validate that *url* uses http:// or https:// with a non-empty host."""
    raw = url or ""
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError(f"Unsupported or invalid control character in URL: {url!r}")
    cleaned = raw.strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not host:
        raise ValueError(f"Unsupported or invalid URL: {url!r}")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        logger.warning(
            "Cleartext http:// URL configured for non-loopback host '%s'; prefer https://.",
            host,
        )
    return cleaned


def _fetch_provider_models(
    provider: str,
    api_key: str,
    base_url: str = "",
    api_style: str = "openai",
) -> list[str]:
    """Fetch available chat model IDs from a provider's API, returning ``[]`` on failure."""
    models: list[str] = []

    try:
        if provider == "anthropic" or (provider == "custom" and api_style == "anthropic"):
            actual_base = validate_http_url(base_url or PROVIDER_REGISTRY["anthropic"]["base_url"]).rstrip("/")
            resp = httpx.get(
                f"{actual_base}/v1/models",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                timeout=10.0,
            )
            resp.raise_for_status()
            for m in resp.json().get("data", []):
                model_id = m.get("id", "")
                if model_id:
                    models.append(model_id)

        elif provider == "ollama":
            ollama_host = validate_http_url(base_url or "http://localhost:11434").rstrip("/")
            if ollama_host.endswith("/v1"):
                ollama_host = ollama_host[:-3]
            try:
                resp = httpx.get(f"{ollama_host}/api/tags", timeout=2.5)
                resp.raise_for_status()
                for m in resp.json().get("models", []):
                    name = m.get("name", "")
                    if name:
                        models.append(name)
            except Exception:
                pass

            if not models and is_local_ollama_url(ollama_host):
                models_root = locate_ollama_models_root()
                if models_root is not None:
                    booted, _ = boot_local_ollama_with_manifests(
                        ollama_host, models_root=models_root
                    )
                    if booted:
                        try:
                            resp2 = httpx.get(f"{ollama_host}/api/tags", timeout=6.0)
                            resp2.raise_for_status()
                            for m in resp2.json().get("models", []):
                                name = m.get("name", "")
                                if name:
                                    models.append(name)
                        except Exception:
                            pass
                    if not models:
                        models.extend(parse_models_from_manifests(models_root))

        elif provider == "gemini":
            headers = {"x-goog-api-key": api_key} if api_key else {}
            resp = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers=headers,
                timeout=20.0,
            )
            resp.raise_for_status()
            for m in resp.json().get("models", []):
                full_name = m.get("name", "")
                model_id = full_name.removeprefix("models/") if full_name else ""
                if model_id and "generateContent" in str(m.get("supportedGenerationMethods", [])):
                    models.append(model_id)

        else:
            actual_base = base_url or _PROVIDER_BASE_URLS.get(provider, "")
            if not actual_base:
                return []
            actual_base = validate_http_url(actual_base).rstrip("/")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            resp = httpx.get(f"{actual_base}/models", headers=headers, timeout=10.0)
            resp.raise_for_status()
            for m in resp.json().get("data", []):
                model_id = m.get("id", "")
                if model_id:
                    models.append(model_id)

    except Exception:
        return []

    models = [
        m for m in models
        if not any(m.lower().startswith(p) for p in _NON_CHAT_PREFIXES)
    ]
    models.sort()
    return models


def _group_by_series(models: list[str]) -> dict[str, list[str]]:
    """Group a flat list of model IDs into series/families."""
    series: dict[str, list[str]] = {}
    for model in models:
        if "/" in model:
            key = model.split("/", 1)[0]
        else:
            lower = model.lower()
            key = next((fam for fam in _KNOWN_FAMILIES if lower.startswith(fam)), None)
            if not key:
                key = model.split("-")[0].split(":")[0].split(".")[0]
        series.setdefault(key, []).append(model)
    return series


def _numbered_pick(items: list[str], label: str, console, allow_all: bool = False) -> str | None:
    """Display a numbered menu and return the chosen item, or ``None`` for custom."""
    offset = 0
    if allow_all:
        console.print("   [bold yellow] 1.[/bold yellow] [italic]Show all models[/italic]")
        offset = 1

    for i, item in enumerate(items, start=1 + offset):
        console.print(f"   [bold white]{i:>2}.[/bold white] {item}")

    console.print(f"   [dim] 0. Enter a custom {label}[/dim]\n")

    max_idx = len(items) + offset
    while True:
        raw = Prompt.ask(
            f"[cyan]Enter number[/cyan] [dim](1–{max_idx}, or 0 for custom)[/dim]",
            default="1",
        ).strip()

        if raw == "0":
            return None

        if raw.isdigit() and 1 <= int(raw) <= max_idx:
            idx = int(raw) - 1
            if allow_all and idx == 0:
                return "__ALL__"
            actual_idx = idx - offset if allow_all else idx
            chosen = items[actual_idx]
            console.print(f"   [green]✓ Selected:[/green] {chosen}\n")
            return chosen

        console.print(f"   [red]Please enter a number between 0 and {max_idx}[/red]")


def _pick_model(
    provider: str,
    api_key: str,
    base_url: str,
    console,
    api_style: str = "openai",
) -> str:
    """Fetch provider models and present a flat or family-grouped interactive picker."""
    console.print(f"\n[dim]Fetching available models from {provider.upper()}...[/dim]")
    models = _fetch_provider_models(provider, api_key, base_url, api_style)

    if not models:
        if provider == "ollama":
            console.print(f"[yellow]{UNABLE_TO_LOCATE_MANIFEST_MSG}[/yellow]")
        else:
            console.print("[yellow]Could not fetch a model list — enter the model name manually.[/yellow]")
        name = ""
        while not name:
            name = Prompt.ask("[cyan]3. Enter model name[/cyan]", default="").strip()
            if not name:
                console.print("   [red]A model name is required.[/red]")
        return name

    if len(models) <= 20:
        console.print(
            f"\n[bold cyan]3. Select a model for [white]{provider.upper()}[/white] "
            f"({len(models)} available)[/bold cyan]\n"
        )
        chosen = _numbered_pick(models, "model name", console)
        return Prompt.ask("[cyan]Custom model name[/cyan]", default="") if chosen is None else chosen

    grouped = _group_by_series(models)
    series_keys = sorted(grouped.keys(), key=str.lower)
    series_labels = [f"{key}  [dim]({len(grouped[key])} models)[/dim]" for key in series_keys]

    console.print(
        f"\n[bold cyan]3a. Select a model series for [white]{provider.upper()}[/white] "
        f"({len(models)} models across {len(series_keys)} families)[/bold cyan]\n"
    )
    chosen_label = _numbered_pick(series_labels, "model name", console, allow_all=True)

    if chosen_label is None:
        return Prompt.ask("[cyan]Custom model name[/cyan]", default="")

    if chosen_label == "__ALL__":
        display = models[:50]
        console.print(f"\n[bold cyan]3b. Select a model ({len(models)} total)[/bold cyan]\n")
        if len(models) > 50:
            console.print(f"   [dim]Showing first 50 of {len(models)}. Enter 0 for custom.[/dim]\n")
        chosen = _numbered_pick(display, "model name", console)
        return Prompt.ask("[cyan]Custom model name[/cyan]", default="") if chosen is None else chosen

    series_key = series_keys[series_labels.index(chosen_label)]
    series_models = sorted(grouped[series_key])
    console.print(
        f"[bold cyan]3b. Select a model from [white]{series_key}[/white] "
        f"({len(series_models)} available)[/bold cyan]\n"
    )
    chosen = _numbered_pick(series_models, "model name", console)
    return Prompt.ask("[cyan]Custom model name[/cyan]", default="") if chosen is None else chosen


def _prompt_valid_url(prompt_label: str, console, default: str = "") -> str:
    """Prompt until a valid http/https URL is supplied."""
    while True:
        raw_url = Prompt.ask(prompt_label, default=default).strip().rstrip("/")
        if not raw_url:
            console.print("   [red]A base URL is required.[/red]")
            continue
        try:
            validate_http_url(raw_url)
        except ValueError as e:
            console.print(f"   [red]{e}[/red]")
            continue
        parsed_host = (urlsplit(raw_url).hostname or "").lower()
        if urlsplit(raw_url).scheme.lower() == "http" and parsed_host not in _LOOPBACK_HOSTS:
            console.print(
                f"   [yellow]Warning: cleartext http:// used for non-loopback host '{parsed_host}'.[/yellow]"
            )
        return raw_url


def run_setup_wizard(config_path: Path, console, is_reconfigure: bool = False) -> None:
    """Interactive setup wizard for first-time setup and reconfigure."""
    title = "Reconfigure" if is_reconfigure else "First-Time Setup"
    console.print(Panel("[bold yellow]Let's set up your AI Brain.[/bold yellow]", title=title))

    provider = Prompt.ask(
        "[cyan]1. Choose your LLM Provider[/cyan]",
        choices=["anthropic", "gemini", "groq", "openai", "ollama", "openrouter", "custom"],
        default="gemini",
    )

    api_key = ""
    base_url = ""
    api_style = "openai"

    if provider == "ollama":
        console.print("[green]Ollama selected - no API key needed! Runs 100% locally.[/green]")
        base_url = _prompt_valid_url("[cyan]2. Ollama base URL[/cyan]", console, default="http://localhost:11434")
        if base_url and not base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
    elif provider == "custom":
        console.print(
            "[green]Custom provider — point Codetrace at any endpoint that speaks the "
            "OpenAI or Anthropic API.[/green]"
        )
        api_style = Prompt.ask(
            "[cyan]2. API style[/cyan]",
            choices=["openai", "anthropic"],
            default="openai",
        )
        if api_style == "anthropic":
            console.print(
                "   [dim]Requests go to {base_url}/v1/messages — give the bare host, "
                "e.g. https://api.anthropic.com[/dim]"
            )
        else:
            console.print(
                "   [dim]Requests go to {base_url}/chat/completions — include the version "
                "path, e.g. https://api.deepseek.com/v1[/dim]"
            )
        base_url = _prompt_valid_url("[cyan]2a. API base URL[/cyan]", console, default="")
        api_key = Prompt.ask(
            "[cyan]2b. API key[/cyan] [dim](leave blank for a local or unauthenticated endpoint)[/dim]",
            password=True,
            default="",
        )
    else:
        api_key = Prompt.ask(f"[cyan]2. Enter your {provider.upper()} API Key[/cyan]", password=True)

    model_name = _pick_model(provider, api_key, base_url, console, api_style)

    context_window = None
    max_output_tokens = None
    model_info = None

    if provider != "ollama":
        from ..core.agents.hardware_tier import get_static_model_info

        try:
            model_info = get_static_model_info(model_name)
        except Exception:
            model_info = None

        detected_context = (model_info or {}).get("context_window")
        detected_output = (model_info or {}).get("max_output_tokens")

        if detected_context or detected_output:
            console.print(
                f"[dim]Detected limits for {model_name}: "
                f"input/context {detected_context or 'unknown'} tokens, "
                f"max output {detected_output or 'unknown'} tokens.[/dim]"
            )
        else:
            console.print(
                f"[yellow]Could not auto-detect token limits for {model_name}; "
                "you can enter them manually or leave blank for defaults.[/yellow]"
            )

        raw_context = Prompt.ask(
            "[cyan]4. Context window[/cyan] "
            "[dim](Enter accepts detected value; blank when unknown)[/dim]",
            default=(
                str(detected_context)
                if isinstance(detected_context, int) and detected_context >= 2048
                else ""
            ),
        ).strip()

        if raw_context:
            if not raw_context.isdigit() or int(raw_context) < 2048:
                console.print(
                    "[yellow]Ignoring invalid context window; "
                    "auto-detection will be used.[/yellow]"
                )
            else:
                context_window = int(raw_context)

        raw_output = Prompt.ask(
            "[cyan]5. Max output tokens[/cyan] "
            "[dim](Enter accepts detected value; blank when unknown)[/dim]",
            default=(
                str(detected_output)
                if isinstance(detected_output, int) and detected_output >= 128
                else ""
            ),
        ).strip()

        if raw_output:
            if not raw_output.isdigit() or int(raw_output) < 128:
                console.print(
                    "[yellow]Ignoring invalid output limit; "
                    "auto-detection will be used.[/yellow]"
                )
            else:
                max_output_tokens = int(raw_output)

    existing_cfg: dict[str, object] = {}
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                existing_cfg = loaded
        except Exception:
            existing_cfg = {}

    config_data: dict[str, object] = {
        "provider": provider.lower(),
        "api_key": api_key,
        "model_name": model_name,
        "base_url": base_url,
    }
    # Keep Ollama num_ctx settings isolated from Cloud context_window settings
    for ollama_key in ("ollama_num_ctx", "ollama_ctx_backoff", "ollama_keep_alive"):
        if ollama_key in existing_cfg:
            config_data[ollama_key] = existing_cfg[ollama_key]
    if "default_context_window" in existing_cfg:
        config_data["default_context_window"] = existing_cfg["default_context_window"]
    if "show_tips" in existing_cfg:
        config_data["show_tips"] = existing_cfg["show_tips"]

    if context_window is not None:
        config_data["context_window"] = context_window
    if max_output_tokens is not None:
        config_data["max_output_tokens"] = max_output_tokens
    if provider == "custom":
        config_data["api_style"] = api_style

    save_user_config(config_data, config_path)
    console.print(f"[bold green]Configuration saved to {config_path}[/bold green]\n")


def ensure_config(console) -> None:
    """Ensure global config exists; otherwise run the setup wizard."""
    global_dir = get_user_codetrace_dir()
    global_dir.mkdir(parents=True, exist_ok=True)
    config_path = get_user_config_path()

    if config_path.exists():
        return

    run_setup_wizard(config_path, console=console, is_reconfigure=False)


def sync_mcp_configs(console, workspace_dir: Path | None = None) -> None:
    """Interactively discover and sync MCP servers across IDE configurations."""
    _sync_mcp_configs_impl(console, workspace_dir=workspace_dir, prompt_fn=Prompt.ask)
