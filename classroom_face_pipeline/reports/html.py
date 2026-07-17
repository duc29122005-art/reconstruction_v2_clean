from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable


def write_html_report(path: str | Path, title: str, sections: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = [f"<html><head><meta charset='utf-8'><title>{_esc(title)}</title></head><body>"]
    body.append(f"<h1>{_esc(title)}</h1>")
    for name, value in sections.items():
        body.append(f"<h2>{_esc(str(name))}</h2>")
        body.append(_render_value(value))
    body.append("</body></html>")
    p.write_text("\n".join(body), encoding="utf-8")


def _render_value(value: Any) -> str:
    if isinstance(value, dict):
        rows = ["<table border='1' cellspacing='0' cellpadding='4'>"]
        for k, v in value.items():
            rows.append(f"<tr><th align='left'>{_esc(str(k))}</th><td>{_render_value(v)}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)
    if isinstance(value, (list, tuple)):
        if not value:
            return "<p>None</p>"
        items = "".join(f"<li>{_render_value(v)}</li>" for v in value[:100])
        return f"<ul>{items}</ul>"
    return f"<span>{_esc(str(value))}</span>"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
