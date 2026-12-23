"""Markdown report generated from a manifest. Descriptive: it restates recorded results only."""

from __future__ import annotations

from typing import Any


def render_markdown(manifest: dict[str, Any]) -> str:
    ladder = manifest["ladder"]
    lines = [
        f"# Evidence Ladder report: {manifest['study_id']}",
        "",
        f"- Model: `{manifest['model']['id']}` at revision `{manifest['model']['revision']}`",
        f"- Layer `{manifest['layer']}`, site `{manifest['site']}`",
        f"- Data: `{manifest['data']['path']}` (SHA-256 `{manifest['data']['sha256']}`)",
        f"- Config SHA-256: `{manifest['config_sha256']}`",
        f"- Written (UTC): {manifest['written_utc']}",
        "",
        "| Rung | Status |",
        "|---|---|",
    ]
    for entry in ladder["rungs"]:
        lines.append(f"| {entry['rung']} | {entry['status']} |")
    lines.append("")
    if ladder["stopped_at"]:
        lines.append(f"The ladder stopped at **{ladder['stopped_at']}**; later rungs were not run.")
    elif any(e["status"] == "not_applicable" for e in ladder["rungs"]):
        lines.append(
            "The enabled rungs ran and passed their recorded criteria. The causal rung is switched "
            "off in the study file, so this run supports no causal claim."
        )
    else:
        lines.append("All four evidence rungs ran and passed their recorded criteria.")
    errors = [e for e in ladder["rungs"] if e["status"] == "error"]
    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {e['rung']}: {e['error']}" for e in errors]
    lines.append("")
    return "\n".join(lines)
