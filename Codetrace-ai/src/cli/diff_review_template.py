"""Self-contained HTML/CSS/JS renderer for the CodeTrace Patch Review Studio."""

from __future__ import annotations

import html as _html
import json

from ..constants import DIFF_REVIEW_HTML_TEMPLATE, DIFF_REVIEW_PLACEHOLDERS

__all__ = ["render_diff_review_html"]


def render_diff_review_html(payload: dict, csrf_token: str = "") -> str:
    """Render self-contained HTML for the CodeTrace PR Diff Review Studio."""
    safe_json = (
        json.dumps(payload, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    safe_token = _html.escape(csrf_token, quote=True)
    safe_proj = _html.escape(str(payload.get("projectName", "Project")), quote=True)

    return (
        DIFF_REVIEW_HTML_TEMPLATE
        .replace(DIFF_REVIEW_PLACEHOLDERS["data"], safe_json)
        .replace(DIFF_REVIEW_PLACEHOLDERS["token"], safe_token)
        .replace(DIFF_REVIEW_PLACEHOLDERS["project"], safe_proj)
    )
