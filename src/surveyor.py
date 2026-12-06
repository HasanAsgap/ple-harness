# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""surveyor.py — Stage 1: survey the task (budget ~8% of task time).

Efficient inventory only: a few exec calls (recursive listing, sizes,
extensions, dates), revision detection, and local-tool detection. Never
dumps hundreds of files into context. Produces a compact SURVEY dict kept
in serve-container memory (never written into the deliverable folder).
"""

from __future__ import annotations

import json
import re
from typing import Any

# Python packages whose presence changes what the executor can do.
TOOL_PACKAGES = [
    "ifcopenshell",
    "ezdxf",
    "openpyxl",
    "pypdf",
    "pdfplumber",
    "scipy",
    "numpy",
    "pandas",
    "docx",
    "matplotlib",
    "trimesh",
    "occwl",
]

REV_PATTERNS = [
    re.compile(r"\bRev\.?\s*([A-Z][0-9]?)\b", re.IGNORECASE),
    re.compile(r"\bRevision\s*([A-Z][0-9]?)\b", re.IGNORECASE),
    re.compile(r"\bR([0-9]{1,2})\b"),
    re.compile(r"_v(\d+)\b", re.IGNORECASE),
]
DATE_PATTERN = re.compile(r"(20\d{2}[-_/.]\d{2}[-_/.]\d{2}|\d{2}[-_/.]\d{2}[-_/.]20\d{2})")


def detect_revision(filename: str) -> str | None:
    """Best-effort revision tag from a file name (Rev C, R4, _v3, date)."""
    for pat in REV_PATTERNS:
        m = pat.search(filename)
        if m:
            return m.group(0)
    m = DATE_PATTERN.search(filename)
    if m:
        return m.group(0)
    return None


def rank_revision(tag: str | None) -> tuple[int, str]:
    """Sort key so the newest revision sorts last.

    Letter revisions (Rev A < Rev B < Rev C), numeric revisions, then dates.
    Unknown revisions sort first (least trusted).
    """
    if not tag:
        return (0, "")
    m = re.search(r"Rev\.?\s*([A-Z])", tag, re.IGNORECASE)
    if m:
        return (2, m.group(1).upper())
    m = re.search(r"R(\d+)", tag)
    if m:
        return (2, f"{int(m.group(1)):03d}")
    m = re.search(r"_v(\d+)", tag, re.IGNORECASE)
    if m:
        return (2, f"{int(m.group(1)):03d}")
    if DATE_PATTERN.search(tag):
        return (1, tag)
    return (0, tag)


def group_revisions(filenames: list[str]) -> dict[str, dict]:
    """Group files that look like revisions of the same document.

    Key: file name with the revision tag stripped. Value: governing (newest)
    file + list of superseded files. Documents without a revision tag are
    their own group with no superseded siblings.
    """
    groups: dict[str, list[tuple[str, str | None]]] = {}
    for name in filenames:
        tag = detect_revision(name)
        base = name
        if tag:
            base = name.replace(tag, "").strip(" _-.")
        groups.setdefault(base, []).append((name, tag))
    out: dict[str, dict] = {}
    for base, entries in groups.items():
        entries.sort(key=lambda item: rank_revision(item[1]))
        governing = entries[-1][0]
        superseded = [name for name, _ in entries[:-1]]
        out[base] = {"governing": governing, "superseded": superseded}
    return out


async def survey(bridge: Any, workdir: str) -> dict:
    """Run the survey against the task container; return the SURVEY dict."""
    survey: dict[str, Any] = {
        "workdir": workdir,
        "files": [],
        "total_files": 0,
        "total_bytes": 0,
        "revision_groups": {},
        "tools": {},
        "errors": [],
    }

    # 1. Recursive inventory (bounded output; head/tail kept by the server).
    inv = await bridge.exec(
        "find . -type f -printf '%s %p\\n' 2>/dev/null | sort -rn | head -n 500",
        timeout_sec=120,
    )
    if inv.get("ok") is False:
        survey["errors"].append(f"inventory failed: {inv.get('error', '')[:200]}")
    else:
        for line in (inv.get("output") or "").splitlines():
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            try:
                size = int(parts[0])
            except ValueError:
                continue
            survey["files"].append({"path": parts[1], "size": size})
            survey["total_bytes"] += size
        survey["total_files"] = len(survey["files"])

    # 2. Revision grouping over file names.
    names = [f["path"] for f in survey["files"]]
    survey["revision_groups"] = group_revisions(names)

    # 3. Local tool detection (one python probe per package family).
    probe = (
        "python3 -c \"import importlib.util, json; "
        "pkgs=['" + "','".join(TOOL_PACKAGES) + "']; "
        "print(json.dumps({p: importlib.util.find_spec(p) is not None for p in pkgs}))\""
    )
    probe_res = await bridge.exec(probe, timeout_sec=60)
    if probe_res.get("ok") is not False:
        try:
            survey["tools"] = json.loads((probe_res.get("output") or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            survey["errors"].append("tool probe output unparsable")

    # 4. Plain-text utilities commonly needed for CAD/PDF work.
    util = await bridge.exec(
        "command -v libreoffice soffice pdftotext python3 uv 2>/dev/null; python3 --version 2>&1",
        timeout_sec=30,
    )
    if util.get("ok") is not False:
        survey["tools"]["cli"] = (util.get("output") or "").strip().splitlines()

    return survey


def survey_to_text(survey: dict) -> str:
    """Compact text form of the SURVEY for pinning in context."""
    lines = [
        f"workdir: {survey.get('workdir')}",
        f"files: {survey.get('total_files')} ({survey.get('total_bytes')} bytes)",
    ]
    exts: dict[str, int] = {}
    for f in survey.get("files", [])[:500]:
        ext = f["path"].rsplit(".", 1)[-1].lower() if "." in f["path"] else "(none)"
        exts[ext] = exts.get(ext, 0) + 1
    lines.append("extensions: " + ", ".join(f"{k}:{v}" for k, v in sorted(exts.items())))
    present = [k for k, v in (survey.get("tools") or {}).items() if v is True]
    lines.append("python packages present: " + (", ".join(sorted(present)) or "none detected"))
    for base, grp in (survey.get("revision_groups") or {}).items():
        if grp.get("superseded"):
            lines.append(
                f"revision: {base} -> governing {grp['governing']} "
                f"(superseded: {', '.join(grp['superseded'])})"
            )
    if survey.get("errors"):
        lines.append("survey errors: " + "; ".join(survey["errors"]))
    return "\n".join(lines)
