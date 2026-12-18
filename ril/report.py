"""Portable exploratory report."""
from datetime import datetime, timezone
import hashlib


def report(raw, overview, sections):
    lines = ["# RIL exploratory report", "", "Created UTC: " + datetime.now(timezone.utc).isoformat(),
             "Input SHA-256: " + hashlib.sha256(raw).hexdigest(), "", overview, "",
             "Findings are exploratory. Review study design and confounding before interpretation."]
    for title, table in sections:
        fence = chr(96) * 3
        lines.extend(["", "## " + title, "", fence + "text", table.to_string(index=False), fence])
    return "\n".join(lines) + "\n"
