# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""planner.py — Stage 2: plan + constraint register (budget ~10% of time).

Deterministic extraction (regex/keyword heuristics) builds the first draft
of the Deliverable Contract and Constraint Register from the verbatim
instruction; the executor's model then refines them. Nothing here branches
on a specific task or dev-task id — every rule is a generic engineering
pattern (file extensions, must/shall language, units, code references).
"""

from __future__ import annotations

import re
from typing import Any

DELIVERABLE_EXTS = ("docx", "xlsx", "pdf", "csv", "json", "ifc", "py", "md", "txt", "pptx", "dxf", "dwg", "zip")

# Quoted paths / bare filenames with a deliverable extension.
PATH_RE = re.compile(
    r"""(?:"|')?((?:[\w./\-]+/)?[\w.\-]+\.(?:docx|xlsx|pdf|csv|json|ifc|py|md|txt|pptx|dxf|dwg|zip))(?:"|')?""",
    re.IGNORECASE,
)

HARD_KEYWORDS = (
    "must", "shall", "required", "mandatory", "minimum", "maximum",
    "at least", "at most", "not exceed", "factor of safety", "safety factor",
    "code", "aisc", "nec", "ashrae", "aci", "ibc", "nema", "ieee",
    "clearance", "setback", "no more than", "no less than", "prohibited",
    "shall not", "must not",
)
OBJECTIVE_KEYWORDS = (
    "minimize", "minimise", "maximize", "maximise", "optimise", "optimize",
    "lowest cost", "least cost", "lightest", "life-cycle", "lcc", "npv",
    "energy", "efficiency", "weight", "cost",
)
RUBRIC_KEYWORDS = (
    "justify", "justification", "explain", "recommend", "go/no-go",
    "decision", "cite", "citation", "reference", "assumption", "discuss",
    "summarise", "summarize", "conclusion",
)

UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(kip|kips|psf|plf|psi|ksi|lb|ft|in|mm|cm|m|kN|MPa|GPa|kW|MW|kWh|A|V|kV|°C|°F|Btu|hp)\b",
    re.IGNORECASE,
)


def extract_deliverable_paths(instruction: str) -> list[str]:
    """All file paths the instruction names, de-duplicated, order kept."""
    seen: list[str] = []
    for m in PATH_RE.finditer(instruction or ""):
        path = m.group(1)
        if path not in seen:
            seen.append(path)
    return seen


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


def _classify(sentence: str) -> str:
    low = sentence.lower()
    if any(k in low for k in HARD_KEYWORDS):
        return "hard"
    if any(k in low for k in OBJECTIVE_KEYWORDS):
        return "objective"
    if any(k in low for k in RUBRIC_KEYWORDS):
        return "rubric"
    return "note"


def extract_constraints(instruction: str) -> dict[str, list[dict]]:
    """Split the instruction into a numbered constraint register.

    Heuristic classification only — the model refines it in the plan step.
    Every entry keeps its verbatim source sentence for traceability.
    """
    register: dict[str, list[dict]] = {"hard": [], "objective": [], "rubric": [], "note": []}
    for sentence in _split_sentences(instruction):
        if len(sentence) < 12:
            continue
        kind = _classify(sentence)
        units = sorted({u.lower() for u in UNIT_RE.findall(sentence)})
        register[kind].append(
            {
                "id": f"{kind.upper()}-{len(register[kind]) + 1}",
                "text": sentence,
                "units": units,
            }
        )
    return register


def build_plan(
    instruction: str,
    survey: dict,
    agent_timeout_sec: int | None,
) -> dict[str, Any]:
    """Build the plan artefacts: contract, constraint register, milestones."""
    paths = extract_deliverable_paths(instruction)
    constraints = extract_constraints(instruction)
    total = agent_timeout_sec or 21_600
    plan: dict[str, Any] = {
        "deliverable_contract": [
            {"path": p, "status": "not_started"} for p in paths
        ],
        "constraints": constraints,
        "milestones": {
            # Fractions of total task time.
            "survey_done_by_frac": 0.08,
            "plan_done_by_frac": 0.18,
            "early_draft_by_frac": 0.45,
            "verify_start_frac": 0.70,
            "wrap_up_sec": 240,
            "early_draft_by_sec": int(total * 0.45),
            "verify_start_sec": int(total * 0.70),
        },
        "survey_files": survey.get("total_files", 0),
        "governing_revisions": {
            base: grp["governing"]
            for base, grp in (survey.get("revision_groups") or {}).items()
            if grp.get("superseded")
        },
    }
    return plan


def constraints_to_text(register: dict[str, list[dict]]) -> str:
    """Compact text form of the register for pinning in context."""
    lines = []
    for kind in ("hard", "objective", "rubric"):
        for item in register.get(kind, []):
            lines.append(f"[{item['id']}] {item['text']}")
    return "\n".join(lines) or "(no constraints extracted)"


def plan_to_text(plan: dict) -> str:
    lines = ["DELIVERABLES:"]
    for d in plan.get("deliverable_contract", []):
        lines.append(f"  - {d['path']} [{d['status']}]")
    lines.append("MILESTONES (fractions of task time):")
    for key, val in plan.get("milestones", {}).items():
        lines.append(f"  {key}: {val}")
    return "\n".join(lines)
