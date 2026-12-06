"""Unit tests for verifier.py Layer 1 (our own code only).

All fixtures are SYNTHETIC files built in-memory here (a hand-made xlsx
zip, a minimal IFC text, a DXF snippet, a .py source). No real task files,
no clone content.
"""
import io
import zipfile

import pytest

from src.verifier import (
    audit_dxf_bytes,
    audit_docx_bytes,
    audit_file_bytes,
    audit_ifc_bytes,
    audit_pdf_bytes,
    audit_py_bytes,
    audit_unit_homogeneity,
    audit_xlsx_bytes,
    heat_load_ua,
    lcc_npv,
    nec_ampacity_derated,
    nec_voltage_drop,
    steel_beam_dc,
    Layer1Report,
    Finding,
)


def make_xlsx(error_cells: dict) -> bytes:
    """Minimal xlsx: [Content_Types], one sheet, optional shared strings."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml",
                    '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                    '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/></Types>')
        rows = ""
        for cell, value in error_cells.items():
            rows += f'<row><c r="{cell}"><v>{value}</v></c></row>'
        zf.writestr("xl/worksheets/sheet1.xml",
                    '<?xml version="1.0"?><worksheet><sheetData>' + rows + '</sheetData></worksheet>')
        zf.writestr("xl/sharedStrings.xml",
                    '<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>ok</t></si></sst>')
    return buf.getvalue()


def test_xlsx_error_cells_detected():
    data = make_xlsx({"A1": "#DIV/0!", "B2": "#REF!", "C3": "42"})
    findings = audit_xlsx_bytes(data)
    errors = [f for f in findings if f.check == "xlsx-error-cell"]
    assert len(errors) == 2
    assert any("#DIV/0!" in f.detail for f in errors)
    assert any("#REF!" in f.detail for f in errors)
    assert all(f.severity == "CRITICAL-HARD" for f in errors)


def test_xlsx_clean_passes():
    data = make_xlsx({"A1": "42", "B2": "3.14"})
    assert audit_xlsx_bytes(data) == []


def test_xlsx_not_a_zip_is_hard_fail():
    findings = audit_xlsx_bytes(b"not a zip at all")
    assert findings and findings[0].severity == "CRITICAL-HARD"


VALID_IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');
FILE_NAME('test.ifc','2026-12-07',('HASAN ASGAP'),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0a1b2c3d4e5f6g7h8i9j0k',#2,'Test',$,$,$,$,$,$,#9);
#2=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#3=IFCWALL('1a2b3c4d5e6f7g8h9i0j1k2l',#2,'Wall',$,#4,$);
#4=IFCLOCALPLACEMENT($,#5);
ENDSEC;
END-ISO-10303-21;
"""


def test_ifc_valid_passes():
    assert audit_ifc_bytes(VALID_IFC.encode()) == []


def test_ifc_missing_header_and_schema():
    findings = audit_ifc_bytes(b"garbage, no step header")
    checks = {f.check for f in findings}
    assert "ifc-header" in checks and "ifc-schema" in checks


def test_ifc_duplicate_guid_is_hard_fail():
    dup = VALID_IFC.replace("#3=IFCWALL('1a2b3c4d5e6f7g8h9i0j1k2l'",
                            "#3=IFCWALL('0a1b2c3d4e5f6g7h8i9j0k'")
    findings = audit_ifc_bytes(dup.encode())
    assert any(f.check == "ifc-guid" for f in findings)


def test_ifc_truncated_is_hard_fail():
    findings = audit_ifc_bytes(VALID_IFC.replace("END-ISO-10303-21;", "").encode())
    assert any(f.check == "ifc-footer" for f in findings)


VALID_DXF = """  0
SECTION
  2
ENTITIES
  0
LINE
  8
0
 10
0.0
 20
0.0
  0
ENDSEC
  0
EOF
"""

EMPTY_DXF = """  0
SECTION
  2
ENTITIES
  0
ENDSEC
  0
EOF
"""


def test_dxf_valid_passes():
    assert audit_dxf_bytes(VALID_DXF.encode()) == []


def test_dxf_empty_entities_is_hard_fail():
    findings = audit_dxf_bytes(EMPTY_DXF.encode())
    assert any(f.check == "dxf-empty" for f in findings)


def test_dxf_no_structure_is_hard_fail():
    assert any(f.check == "dxf-structure" for f in audit_dxf_bytes(b"hello"))


def test_py_compile_ok_and_syntax_error():
    assert audit_py_bytes(b"x = 1 + 2\nprint(x)\n") == []
    findings = audit_py_bytes(b"def broken(:\n")
    assert findings and findings[0].check == "py-syntax"
    assert audit_py_bytes(b"") and audit_py_bytes(b"")[0].check == "py-empty"


def test_docx_valid_and_broken():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml",
                    '<?xml version="1.0"?><w:document><w:body><w:p><w:t>'
                    + "Engineering report with plenty of text content here." * 3
                    + '</w:t></w:p></w:body></w:document>')
    assert audit_docx_bytes(buf.getvalue()) == []
    assert audit_docx_bytes(b"not a docx")[0].check == "docx-structure"


def test_pdf_header_and_pages():
    good = b"%PDF-1.7\n1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj\n2 0 obj<</Type /Pages /Kids [3 0 R]>>endobj\n3 0 obj<</Type /Page>>endobj\n%%EOF"
    assert audit_pdf_bytes(good) == []
    assert audit_pdf_bytes(b"not a pdf")[0].check == "pdf-header"


def test_audit_dispatch_by_extension():
    assert audit_file_bytes("a.xlsx", make_xlsx({"A1": "#VALUE!"}))
    assert audit_file_bytes("a.txt", b"") and audit_file_bytes("a.txt", b"")[0].check == "file-empty"
    assert audit_file_bytes("a.unknown", b"anything") == []


# --- closed-form solvers ----------------------------------------------------

def test_steel_beam_dc():
    # Consistent inch units: w=1/12 kip/in, L=240 in -> M=600 kip-in;
    # Fy=50 ksi, Zx=20 in^3 -> phi*Mn = 0.9*50*20 = 900 kip-in -> D/C=0.667
    res = steel_beam_dc(1.0 / 12.0, 240.0, 50.0, 20.0)
    assert res["M_max"] == pytest.approx(600.0)
    assert res["phi_Mn"] == pytest.approx(900.0)
    assert res["D/C"] == pytest.approx(600.0 / 900.0)
    assert res["pass"] is True
    # Overloaded: Zx=10 -> phi*Mn=450 -> D/C=1.333 -> fail
    assert steel_beam_dc(1.0 / 12.0, 240.0, 50.0, 10.0)["pass"] is False
    with pytest.raises(ValueError):
        steel_beam_dc(1.0, 0.0, 50.0, 20.0)


def test_nec_voltage_drop_and_ampacity():
    # 100 A, 100 ft, 1/0 AWG (105600 cmil), copper K=12.9, 1-phase:
    # VD = 2*12.9*100*100/105600 = 2.443 V
    res = nec_voltage_drop(100.0, 100.0, 105600.0)
    assert res["VD_volts"] == pytest.approx(2.443, abs=0.01)
    # 3-phase factor 1.732
    res3 = nec_voltage_drop(100.0, 100.0, 105600.0, phases=3)
    assert res3["VD_volts"] == pytest.approx(2.443 * 1.732 / 2.0, abs=0.01)
    der = nec_ampacity_derated(150.0, temp_factor=0.91, fill_factor=0.8)
    assert der["derated"] == pytest.approx(150.0 * 0.91 * 0.8)


def test_heat_load_and_lcc():
    assert heat_load_ua(0.5, 100.0, 20.0)["Q"] == pytest.approx(1000.0)
    # NPV: 100/yr for 2 years at 10% + 50 first cost
    npv = lcc_npv(100.0, 2, 0.10, first_cost=50.0)["NPV"]
    assert npv == pytest.approx(50 + 100 / 1.1 + 100 / 1.21)


def test_unit_homogeneity_flags_mixed_systems():
    mixed = "Beam length 20 ft, load 5 kN/m, Fy 50 ksi, slab 200 mm thick."
    findings = audit_unit_homogeneity(mixed)
    assert len(findings) == 1 and findings[0].check == "units-mixed"
    assert audit_unit_homogeneity("Beam 20 ft, load 1 kip/ft, Fy 50 ksi.") == []
    assert audit_unit_homogeneity("Slab 200 mm, load 5 kN/m.") == []


def test_layer1_report_pass_fail():
    ok = Layer1Report(checked_files=["a.xlsx"])
    assert ok.passed is True
    bad = Layer1Report(
        findings=[Finding("CRITICAL-HARD", "xlsx-error-cell", "err")],
        checked_files=["a.xlsx"],
    )
    assert bad.passed is False and len(bad.hard_failures) == 1
    assert "FAIL" in bad.to_text()
    risky = Layer1Report(zero_score_risks=["deliverable missing: b.pdf"])
    assert risky.passed is False
