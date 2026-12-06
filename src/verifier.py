# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""verifier.py — Stage 4: verification & refinement (budget ~25% of time).

Layer 1 — DETERMINISTIC ($0 LLM cost). Pure-python audits over deliverable
bytes, dependency-free (zipfile/regex only, so they run even when the task
container lacks ifcopenshell/openpyxl):
  - path/existence, non-empty, no symlink, zip extractable
  - .xlsx: scan every sheet/shared-string for Excel error literals
    (#REF! #DIV/0! #VALUE! #NAME? #N/A) and broken defined names
  - .ifc: ISO-10303-21 header, FILE_SCHEMA IFC4, duplicate GUIDs,
    entity census, SI units present
  - .dxf: section structure, non-empty ENTITIES
  - .py: compile check (syntax) — execution is done via bridge exec
  - .docx/.pdf: non-empty readable text
  - closed-form solvers (generic engineering primitives, per standard):
    AISC-style steel beam D/C, NEC voltage-drop + ampacity derating,
    ASHRAE-style heat load + LCC/NPV, unit-homogeneity audit
  - zero-score audit: every contracted deliverable exists and is gradable

Layer 2 — FRESH-CONTEXT PE VERIFIER. A brand-new model conversation that
receives ONLY the verbatim instruction, CONSTRAINTS, Layer-1 results and
the deliverable files — never the worker's reasoning history. It returns
PASS or prioritised findings ([HARD-FAIL] / [OBJECTIVE-GAP] / [RUBRIC-GAP]).

Revision authority: before any objective optimisation round, compliant
deliverables are backed up in the task container; if optimisation breaks
even one hard constraint, the backup is restored automatically.
"""

from __future__ import annotations

import base64
import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Optional

from . import prompts

EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NULL!", "#NUM!")
GRADABLE_EXTS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".py", ".html", ".xml", ".docx", ".xlsx", ".pptx", ".pdf"}


@dataclass
class Finding:
    severity: str  # CRITICAL-HARD | OBJECTIVE | RUBRIC | INFO
    check: str
    detail: str
    evidence: str = ""

    def tag(self) -> str:
        mapping = {
            "CRITICAL-HARD": "[HARD-FAIL]",
            "OBJECTIVE": "[OBJECTIVE-GAP]",
            "RUBRIC": "[RUBRIC-GAP]",
        }
        return mapping.get(self.severity, "[INFO]")


@dataclass
class Layer1Report:
    findings: list[Finding] = field(default_factory=list)
    checked_files: list[str] = field(default_factory=list)
    zero_score_risks: list[str] = field(default_factory=list)

    @property
    def hard_failures(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "CRITICAL-HARD"]

    @property
    def passed(self) -> bool:
        return not self.hard_failures and not self.zero_score_risks

    def to_text(self) -> str:
        lines = [f"Layer-1 checked files: {len(self.checked_files)}"]
        for f in self.findings:
            lines.append(f"{f.tag()} {f.check}: {f.detail} {f.evidence}".rstrip())
        for risk in self.zero_score_risks:
            lines.append(f"[ZERO-SCORE-RISK] {risk}")
        if self.passed:
            lines.append("LAYER-1 VERDICT: PASS")
        else:
            lines.append(
                f"LAYER-1 VERDICT: FAIL ({len(self.hard_failures)} hard, "
                f"{len(self.zero_score_risks)} zero-score risks)"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Byte-level audits (pure functions over bytes — unit-testable offline)
# ---------------------------------------------------------------------------

def audit_xlsx_bytes(data: bytes, name: str = "workbook.xlsx") -> list[Finding]:
    findings: list[Finding] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return [Finding("CRITICAL-HARD", "xlsx-zip", f"{name} is not a valid zip/xlsx container")]
    names = zf.namelist()
    sheet_xmls = [n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)]
    if not sheet_xmls:
        findings.append(Finding("CRITICAL-HARD", "xlsx-sheets", f"{name} has no worksheets"))
    for entry in names:
        if not entry.endswith(".xml"):
            continue
        try:
            text = zf.read(entry).decode("utf-8", errors="replace")
        except KeyError:
            continue
        for err in EXCEL_ERRORS:
            for m in re.finditer(re.escape(err), text):
                ctx = text[max(0, m.start() - 60): m.start() + 60].replace("\n", " ")
                findings.append(
                    Finding("CRITICAL-HARD", "xlsx-error-cell",
                            f"{name}:{entry} contains Excel error {err}", ctx)
                )
        # Broken defined names / external links that usually accompany #REF!
        if "<definedName" in text and "#REF!" in text:
            findings.append(Finding("CRITICAL-HARD", "xlsx-defined-name",
                                    f"{name}:{entry} has a defined name resolving to #REF!"))
    return findings


def audit_ifc_bytes(data: bytes, name: str = "model.ifc") -> list[Finding]:
    findings: list[Finding] = []
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception:
        return [Finding("CRITICAL-HARD", "ifc-decode", f"{name} is not decodable text")]
    if not text.startswith("ISO-10303-21;"):
        findings.append(Finding("CRITICAL-HARD", "ifc-header",
                                f"{name} lacks the ISO-10303-21 STEP header"))
    if "FILE_SCHEMA" not in text:
        findings.append(Finding("CRITICAL-HARD", "ifc-schema",
                                f"{name} has no FILE_SCHEMA declaration"))
    elif not re.search(r"FILE_SCHEMA\(\('IFC4", text):
        findings.append(Finding("CRITICAL-HARD", "ifc-schema",
                                f"{name} is not IFC4 (FILE_SCHEMA is not IFC4x)"))
    if "END-ISO-10303-21;" not in text:
        findings.append(Finding("CRITICAL-HARD", "ifc-footer",
                                f"{name} is truncated (no END-ISO-10303-21;)"))
    guids = re.findall(r"'([0-9A-Za-z_$]{22})'", text)
    dupes = {g for g in guids if guids.count(g) > 1}
    if dupes:
        findings.append(Finding("CRITICAL-HARD", "ifc-guid",
                                f"{name} has {len(dupes)} duplicated GlobalIds",
                                ", ".join(sorted(dupes)[:5])))
    products = len(re.findall(r"#\d+=IFC\w+\(", text))
    if products == 0:
        findings.append(Finding("CRITICAL-HARD", "ifc-empty",
                                f"{name} contains no IFC product entities"))
    if "IFCSIUNIT" not in text and "IFCCONVERSIONBASEDUNIT" not in text:
        findings.append(Finding("OBJECTIVE", "ifc-units",
                                f"{name} declares no SI/conversion units"))
    return findings


def audit_dxf_bytes(data: bytes, name: str = "drawing.dxf") -> list[Finding]:
    findings: list[Finding] = []
    text = data.decode("utf-8", errors="replace")
    if "SECTION" not in text or "EOF" not in text:
        findings.append(Finding("CRITICAL-HARD", "dxf-structure",
                                f"{name} lacks DXF SECTION/EOF structure"))
        return findings
    if "ENTITIES" not in text:
        findings.append(Finding("CRITICAL-HARD", "dxf-entities",
                                f"{name} has no ENTITIES section"))
    else:
        ent = text.split("ENTITIES", 1)[1].split("ENDSEC", 1)[0]
        if len(re.findall(r"^\s*(LINE|CIRCLE|ARC|LWPOLYLINE|POLYLINE|INSERT|TEXT|MTEXT|3DFACE|SOLID)\s*$", ent, re.MULTILINE)) == 0:
            findings.append(Finding("CRITICAL-HARD", "dxf-empty",
                                    f"{name} ENTITIES section has no drawable entities"))
    return findings


def audit_py_bytes(data: bytes, name: str = "solution.py") -> list[Finding]:
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError:
        return [Finding("CRITICAL-HARD", "py-decode", f"{name} is not valid UTF-8")]
    try:
        compile(source, name, "exec")
    except SyntaxError as exc:
        return [Finding("CRITICAL-HARD", "py-syntax",
                        f"{name} fails to compile: {exc.msg} (line {exc.lineno})")]
    if not source.strip():
        return [Finding("CRITICAL-HARD", "py-empty", f"{name} is empty")]
    return []


def audit_docx_bytes(data: bytes, name: str = "report.docx") -> list[Finding]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    except (zipfile.BadZipFile, KeyError):
        return [Finding("CRITICAL-HARD", "docx-structure",
                        f"{name} is not a valid .docx (no word/document.xml)")]
    text = re.sub(r"<[^>]+>", " ", xml)
    if len(text.strip()) < 50:
        return [Finding("CRITICAL-HARD", "docx-empty",
                        f"{name} contains almost no readable text")]
    return []


def audit_pdf_bytes(data: bytes, name: str = "report.pdf") -> list[Finding]:
    if not data.startswith(b"%PDF-"):
        return [Finding("CRITICAL-HARD", "pdf-header", f"{name} lacks the %PDF header")]
    if b"%%EOF" not in data[-2048:]:
        return [Finding("OBJECTIVE", "pdf-eof", f"{name} may be truncated (no %%EOF near end)")]
    pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
    if pages == 0:
        return [Finding("CRITICAL-HARD", "pdf-pages", f"{name} declares no pages")]
    return []


def audit_zip_bytes(data: bytes, path: str) -> list[Finding]:
    """Validate a ZIP archive. Many dev deliverables are submission.zip, so a
    corrupt or empty archive is a zero-score risk, not a silent pass."""
    import io
    import zipfile

    name = path.rsplit("/", 1)[-1]
    if len(data) < 22:  # smallest valid empty ZIP (end-of-central-dir record)
        return [Finding("CRITICAL-HARD", "zip-invalid",
                        f"{name} is not a valid ZIP archive")]
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            bad = zf.testzip()
            if bad is not None:
                return [Finding("CRITICAL-HARD", "zip-corrupt",
                                f"{name}: member {bad} fails CRC check")]
            members = [i for i in zf.infolist() if not i.is_dir()]
            if not members:
                return [Finding("CRITICAL-HARD", "zip-empty",
                                f"{name} contains no files")]
    except zipfile.BadZipFile:
        return [Finding("CRITICAL-HARD", "zip-invalid",
                        f"{name} is not a valid ZIP archive")]
    return []


def audit_file_bytes(path: str, data: bytes) -> list[Finding]:
    """Dispatch by extension; unknown extensions get existence/size only."""
    low = path.lower()
    if low.endswith(".xlsx"):
        return audit_xlsx_bytes(data, path)
    if low.endswith(".zip"):
        return audit_zip_bytes(data, path)
    if low.endswith(".ifc"):
        return audit_ifc_bytes(data, path)
    if low.endswith(".dxf"):
        return audit_dxf_bytes(data, path)
    if low.endswith(".py"):
        return audit_py_bytes(data, path)
    if low.endswith(".docx"):
        return audit_docx_bytes(data, path)
    if low.endswith(".pdf"):
        return audit_pdf_bytes(data, path)
    if low.endswith((".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".xml", ".html")):
        if not data.strip():
            return [Finding("CRITICAL-HARD", "file-empty", f"{path} is empty")]
    return []


# ---------------------------------------------------------------------------
# Closed-form solvers (generic engineering primitives, per standard)
# ---------------------------------------------------------------------------

def steel_beam_dc(uniform_load: float, span: float, fy: float, z_x: float,
                  load_unit: str = "kip/ft", span_unit: str = "ft") -> dict:
    """AISC-style beam demand/capacity for a simply supported beam under
    uniform load. Closed form: M_max = w L^2 / 8; phi*M_n = 0.9 * Fy * Zx.
    Inputs in consistent units (w in force/length, L in length, Fy in
    force/area, Zx in length^3); returns D/C and pass/fail at D/C <= 1.0.
    """
    if span <= 0 or fy <= 0 or z_x <= 0:
        raise ValueError("span, fy and Zx must be positive")
    m_max = uniform_load * span * span / 8.0
    phi_mn = 0.9 * fy * z_x
    dc = m_max / phi_mn if phi_mn else math.inf
    return {
        "M_max": m_max, "phi_Mn": phi_mn, "D/C": dc,
        "pass": dc <= 1.0, "load_unit": load_unit, "span_unit": span_unit,
    }


def nec_voltage_drop(current_a: float, length_ft: float, cmil: float,
                     k: float = 12.9, phases: int = 1) -> dict:
    """NEC Ch. 9 Table 8 / Table 9 style voltage drop (copper, uncoated).
    VD = 2*K*I*L/CM (1-phase) or 1.732*K*I*L/CM (3-phase).
    Recommended limit 3% branch / 5% total (NEC 210.19(A) FPN)."""
    if cmil <= 0 or length_ft < 0 or current_a < 0:
        raise ValueError("invalid voltage-drop inputs")
    factor = 2.0 if phases == 1 else 1.732
    vd = factor * k * current_a * length_ft / cmil
    return {"VD_volts": vd, "phases": phases, "K": k}


def nec_ampacity_derated(base_ampacity: float, temp_factor: float = 1.0,
                         fill_factor: float = 1.0) -> dict:
    """NEC 310.15(B) derating: I' = I * temp_correction * adjustment."""
    derated = base_ampacity * temp_factor * fill_factor
    return {"base": base_ampacity, "derated": derated,
            "temp_factor": temp_factor, "fill_factor": fill_factor}


def heat_load_ua(u_value: float, area: float, delta_t: float) -> dict:
    """ASHRAE-style conduction load Q = U * A * dT (steady state)."""
    q = u_value * area * delta_t
    return {"Q": q, "U": u_value, "A": area, "dT": delta_t}


def lcc_npv(annual_cost: float, years: int, discount_rate: float,
            first_cost: float = 0.0) -> dict:
    """Life-cycle cost NPV: first cost + sum of discounted annual costs."""
    if years < 0 or discount_rate < -0.99:
        raise ValueError("invalid LCC inputs")
    npv = first_cost
    for year in range(1, years + 1):
        npv += annual_cost / ((1.0 + discount_rate) ** year)
    return {"NPV": npv, "first_cost": first_cost,
            "annual_cost": annual_cost, "years": years}


UNIT_SYSTEMS = {
    "si": {"mm", "cm", "m", "km", "kn", "mpa", "gpa", "kw", "mw", "kwh", "kg", "n"},
    "imperial": {"in", "ft", "kip", "kips", "psf", "plf", "psi", "ksi", "lb", "btu", "hp"},
}


def audit_unit_homogeneity(text: str) -> list[Finding]:
    """Flag documents that mix SI and imperial units — a classic
    cross-document trap. Returns INFO-level findings (never a hard fail on
    its own: mixed units can be legitimate with explicit conversions)."""
    found: dict[str, set[str]] = {"si": set(), "imperial": set()}
    for token in re.findall(r"\b\d+(?:\.\d+)?\s*([A-Za-z°]+)\b", text or ""):
        low = token.lower().strip("°")
        for system, units in UNIT_SYSTEMS.items():
            if low in units:
                found[system].add(low)
    if found["si"] and found["imperial"]:
        return [Finding("INFO", "units-mixed",
                        "Document mixes SI and imperial units; verify every "
                        "conversion explicitly",
                        f"SI: {sorted(found['si'])}; imperial: {sorted(found['imperial'])}")]
    return []


# ---------------------------------------------------------------------------
# Layer 1 over the bridge + Layer 2 fresh-context PE verifier
# ---------------------------------------------------------------------------

async def run_layer1(bridge: Any, contract: list[dict]) -> Layer1Report:
    """Run all deterministic audits against deliverables in the task container."""
    import os.path

    report = Layer1Report()
    for item in contract:
        path = item.get("path", "")
        if not path:
            continue
        if path.endswith("/"):
            # Directory deliverable (13/29 dev tasks list whole directories
            # such as /filesystem/ or /app/files/). The evaluator's read
            # fails on a directory by design, so check existence + non-
            # emptiness via exec instead — otherwise every such task would
            # be a false zero-score risk.
            res = await bridge.exec(
                f'if [ -d "{path}" ]; then '
                f'find "{path}" -mindepth 1 -print -quit | grep -q . '
                f"&& echo DIR_OK || echo DIR_EMPTY; else echo DIR_MISSING; fi",
                timeout_sec=60,
            )
            out = (res.get("output") or "").strip()
            if res.get("exit_code") == 0 and "DIR_OK" in out:
                report.checked_files.append(path)
            elif "DIR_EMPTY" in out:
                report.zero_score_risks.append(
                    f"deliverable directory is empty: {path}"
                )
            else:
                report.zero_score_risks.append(
                    f"deliverable directory missing/unreadable: {path}"
                )
            continue
        res = await bridge.read_file(path)
        if not res.get("ok"):
            report.zero_score_risks.append(
                f"deliverable missing/unreadable: {path} ({res.get('error', '')[:120]})"
            )
            continue
        size = int(res.get("size") or 0)
        if size == 0:
            report.zero_score_risks.append(f"deliverable is empty: {path}")
            continue
        report.checked_files.append(path)
        data = base64.b64decode(res.get("content_b64") or "")
        report.findings.extend(audit_file_bytes(path, data))
        # Unit-homogeneity scan for text-ish deliverables.
        ext = os.path.splitext(path)[1].lower()
        if ext in (".txt", ".md", ".csv", ".json", ".py"):
            try:
                report.findings.extend(
                    audit_unit_homogeneity(data.decode("utf-8", errors="replace"))
                )
            except Exception:
                pass
    return report


async def run_layer2(
    llm_client: Any,
    instruction: str,
    constraints_text: str,
    layer1: Layer1Report,
    deliverable_excerpts: str,
    max_findings_chars: int = 60_000,
    bridge: Any = None,
) -> dict:
    """Fresh-context PE review. The model sees ONLY instruction + constraints
    + Layer-1 results + deliverable excerpts — never worker reasoning.

    ``bridge`` (when given) makes the review call cancellable: a plain
    chat call could block for minutes while the evaluator's cancel waits.
    """
    messages = [
        {"role": "system", "content": prompts.VERIFIER_PE_SYSTEM},
        {
            "role": "user",
            "content": (
                "TASK INSTRUCTION (verbatim):\n" + instruction + "\n\n"
                "CONSTRAINT REGISTER:\n" + constraints_text + "\n\n"
                "LAYER-1 DETERMINISTIC AUDIT:\n" + layer1.to_text() + "\n\n"
                "DELIVERABLE EXCERPTS:\n"
                + deliverable_excerpts[:max_findings_chars]
            ),
        },
    ]
    if bridge is not None:
        from src.llm_client import chat_cancellable

        result = await chat_cancellable(llm_client, bridge, messages)
    else:
        result = await llm_client.chat(messages)
    findings: list[dict] = []
    verdict = "UNKNOWN"
    for line in result.text.splitlines():
        line = line.strip()
        if line.startswith("VERDICT:"):
            verdict = line[len("VERDICT:"):].strip()
        elif line.startswith(("[HARD-FAIL]", "[OBJECTIVE-GAP]", "[RUBRIC-GAP]")) or line.startswith("PASS "):
            findings.append({"line": line})
    if verdict == "UNKNOWN":
        # Robust fallback: some models answer with a bare "PASS" line or
        # omit the VERDICT line entirely. A bare first-meaningful-line PASS
        # is a pass; with no VERDICT line and no [HARD-FAIL] lines, the
        # review found nothing hard — treat as PASS with a note instead of
        # blocking the task on a formatting miss.
        first = next(
            (ln.strip() for ln in result.text.splitlines() if ln.strip()), ""
        )
        if first.upper().startswith("PASS"):
            verdict = "PASS"
        elif not any(f["line"].startswith("[HARD-FAIL]") for f in findings):
            verdict = "PASS (no explicit verdict line)"
    return {
        "verdict": verdict,
        "findings": findings,
        "raw": result.text,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


async def backup_deliverables(bridge: Any, paths: list[str], backup_dir: str = "/tmp/ple_backup") -> bool:
    """Copy compliant deliverables aside before an optimisation round."""
    quoted = " ".join(f'"{p}"' for p in paths if p)
    if not quoted:
        return False
    res = await bridge.exec(
        f"mkdir -p {backup_dir} && cp --parents {quoted} {backup_dir}/ 2>&1",
        timeout_sec=120,
    )
    return res.get("exit_code") == 0


async def rollback_deliverables(bridge: Any, paths: list[str], backup_dir: str = "/tmp/ple_backup") -> bool:
    """Restore the pre-optimisation backup (revision authority)."""
    quoted = " ".join(f'"{p}"' for p in paths if p)
    if not quoted:
        return False
    res = await bridge.exec(
        f"cp -r {backup_dir}/. / 2>&1; echo restored:$?",
        timeout_sec=120,
    )
    return res.get("exit_code") == 0
