import colorsys
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from rich.panel import Panel
from rich.progress import ProgressColumn, Task
from rich.prompt import Prompt
from rich.text import Text

from ..core.system_info import get_system_info


class GradientBarColumn(ProgressColumn):
    """A sleek progress bar that transitions from yellow to orange."""

    def __init__(self, bar_width: int = 40):
        self.bar_width = bar_width
        super().__init__()

    def render(self, task: "Task") -> Text:
        total = task.total if task.total is not None else 100
        progress = task.completed / total if total > 0 else 0

        hue = 0.15 - (progress * 0.10)
        r, g, b = colorsys.hsv_to_rgb(max(0.0, hue), 0.9, 1.0)
        hex_color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"

        filled = int(self.bar_width * progress)
        empty = self.bar_width - filled

        return Text.assemble(
            ("[", "dim"),
            ("\u2500" * filled, f"bold {hex_color}"),
            ("\u2500" * empty, "dim white"),
            ("]", "dim"),
            (f" {int(progress * 100)}%", f"bold {hex_color}"),
        )


def print_system_info_panel(console) -> None:
    """Print a compact system environment panel."""
    sys_info = get_system_info()
    device_color = {"cuda": "green", "mps": "green", "cpu": "yellow"}.get(sys_info.device, "white")
    lines = [
        f"  [bold]OS[/bold]       [cyan]{sys_info.os_name}[/cyan]  [dim]{sys_info.os_version}  {sys_info.arch}[/dim]",
        f"  [bold]Compute[/bold]  [{device_color}]{sys_info.embed_device_label}[/{device_color}]"
        + (f"  [dim]{sys_info.gpu_name}[/dim]" if sys_info.gpu_name else ""),
        f"  [bold]RAM[/bold]      {sys_info.ram_available_gb:.1f} GB free / {sys_info.ram_total_gb:.1f} GB total  "
        f"[dim]· {sys_info.cpu_cores} CPU cores[/dim]",
    ]
    console.print(
        Panel(
            "\n".join(lines),
            title="[bold dim]System Environment[/bold dim]",
            border_style="dim",
            padding=(0, 1),
        )
    )

CODETRACE_LOGO = r"""
 ██████  ██████  ██████  ███████ ████████ ██████   █████   ██████ ███████
██      ██    ██ ██   ██ ██         ██    ██   ██ ██   ██ ██      ██
██      ██    ██ ██   ██ █████      ██    ██████  ███████ ██      █████
██      ██    ██ ██   ██ ██         ██    ██   ██ ██   ██ ██      ██
 ██████  ██████  ██████  ███████    ██    ██   ██ ██   ██  ██████ ███████"""


def _installed_version() -> str:
    try:
        return version("codetrace-ai")
    except PackageNotFoundError:
        return "dev"


def print_banner(console) -> None:
    """Print Codetrace ASCII art with a red-to-yellow gradient."""
    lines = [line for line in CODETRACE_LOGO.split("\n") if line.strip()]
    max_len = max(len(line) for line in lines) if lines else 1

    for line in lines:
        rich_text = Text()
        for i, char in enumerate(line):
            progress = i / max_len if max_len > 0 else 0
            hue = 0.02 + (progress * 0.12)
            r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
            hex_color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
            rich_text.append(char, style=hex_color)
        console.print(rich_text)

    # Tagline block, indented to sit under the wordmark.
    console.print(
        "  [bold dark_orange]⚡ Autonomous System Architect[/bold dark_orange]"
        f"  [dim]·  v{_installed_version()}[/dim]"
    )
    console.print(
        "  [dim]Local-first code intelligence — call graphs · blast-radius · semantic search[/dim]"
    )
    # console.print(
    #     "  [cyan]Shape Codetrace →[/cyan] "
    #     "[underline blue]https://github.com/Viraj465/CodeTrace-ai/discussions/5[/underline blue]\n"
    # )


def show_diff_panel(console, pending: dict) -> bool:
    """Display a diff preview and ask whether to apply it."""
    file_path = pending["file_path"]
    diff_lines = pending["diff"]
    is_new = pending["is_new_file"]

    from rich.text import Text as RichText

    max_preview_lines = 80
    if is_new:
        content_lines = pending["content"].splitlines()
        title = f"New File: {Path(file_path).name} ({len(content_lines)} lines)"
        diff_text = RichText()
        width = len(str(min(len(content_lines), max_preview_lines))) or 1
        for i, line in enumerate(content_lines[:max_preview_lines], start=1):
            diff_text.append(f"{i:>{width}} ", style="dim")
            diff_text.append(f"+ {line}\n", style="green")
        if len(content_lines) > max_preview_lines:
            rem = len(content_lines) - max_preview_lines
            diff_text.append(f"  ... (+{rem} more lines)\n", style="dim")
    else:
        title = f"Proposed Edit: {Path(file_path).name}"
        diff_text = RichText()
        for idx, line in enumerate(diff_lines):
            if idx >= max_preview_lines:
                rem = len(diff_lines) - max_preview_lines
                diff_text.append(f"  ... (+{rem} more diff lines)\n", style="dim")
                break
            line_clean = line.rstrip("\n").rstrip("\r")
            if line_clean.startswith("+++") or line_clean.startswith("---"):
                diff_text.append(f"{line_clean}\n", style="bold")
            elif line_clean.startswith("+"):
                diff_text.append(f"{line_clean}\n", style="green")
            elif line_clean.startswith("-"):
                diff_text.append(f"{line_clean}\n", style="red")
            elif line_clean.startswith("@@"):
                diff_text.append(f"{line_clean}\n", style="cyan")
            else:
                diff_text.append(f"{line_clean}\n")

    console.print()
    console.print(
        Panel(
            diff_text,
            title=title,
            subtitle=f"[dim]{file_path}[/dim]",
            border_style="yellow",
        )
    )

    choice = Prompt.ask(
        "  [bold yellow]Apply this change?[/bold yellow]",
        choices=["y", "n"],
        default="n",
    )
    return choice.lower() == "y"


def group_pending_writes_by_root_dir(pending_writes: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group proposed edits by top-level directory for batched approvals."""
    grouped: "OrderedDict[str, list[dict]]" = OrderedDict()
    for pw in pending_writes:
        p = Path(pw["file_path"])
        parts = list(p.parts)
        if p.is_absolute():
            key = parts[1] if len(parts) > 1 else "<root>"
        else:
            key = parts[0] if parts else "<root>"
        grouped.setdefault(key, []).append(pw)
    return list(grouped.items())
