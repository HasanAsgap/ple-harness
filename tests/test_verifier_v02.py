"""Unit tests for v0.2 verifier additions: .zip audit, directory
deliverables in Layer 1, and robust Layer-2 verdict parsing.
"""
import base64
import io
import zipfile

import pytest
import pytest_asyncio

from src.llm_client import ChatResult
from src.verifier import (
    Layer1Report,
    audit_file_bytes,
    audit_zip_bytes,
    run_layer1,
    run_layer2,
)


def make_zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_valid_passes():
    assert audit_zip_bytes(make_zip({"a.txt": "hello"}), "submission.zip") == []
    assert audit_file_bytes("submission.zip", make_zip({"a.txt": "hello"})) == []


def test_zip_random_bytes_is_hard_fail():
    findings = audit_zip_bytes(b"not a zip at all", "submission.zip")
    assert findings and findings[0].severity == "CRITICAL-HARD"
    assert findings[0].check == "zip-invalid"


def test_zip_empty_archive_is_hard_fail():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    findings = audit_zip_bytes(buf.getvalue(), "submission.zip")
    assert findings and findings[0].check == "zip-empty"
    assert findings[0].severity == "CRITICAL-HARD"


def test_zip_truncated_is_hard_fail():
    data = make_zip({"a.txt": "hello world, this is a longer member"})
    findings = audit_zip_bytes(data[: len(data) // 2], "submission.zip")
    assert findings and findings[0].severity == "CRITICAL-HARD"


def test_zip_corrupt_member_crc_is_hard_fail():
    # ZIP_STORED member: flip one byte of the stored file data -> CRC fails.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("a.txt", b"0123456789ABCDEF")
    raw = bytearray(buf.getvalue())
    idx = raw.find(b"0123456789ABCDEF")
    assert idx > 0
    raw[idx + 3] ^= 0xFF
    findings = audit_zip_bytes(bytes(raw), "submission.zip")
    assert findings and findings[0].check == "zip-corrupt"
    assert findings[0].severity == "CRITICAL-HARD"


class FakeBridge:
    def __init__(self, files=None, dirs=None):
        self.files = dict(files or {})
        self.dirs = dict(dirs or {})
        self.cancelled = False

    async def read_file(self, path):
        if path in self.files:
            data = self.files[path]
            return {"ok": True, "size": len(data),
                    "content_b64": base64.b64encode(data).decode()}
        return {"ok": False, "error": f"not found: {path}"}

    async def exec(self, command, timeout_sec=None):
        import re as _re
        if '[ -d "' in command:
            path = _re.findall(r'"([^"]+)"', command)[0]
            if path in self.dirs and self.dirs[path]:
                return {"exit_code": 0, "output": "DIR_OK"}
            if path in self.dirs:
                return {"exit_code": 0, "output": "DIR_EMPTY"}
            return {"exit_code": 0, "output": "DIR_MISSING"}
        return {"exit_code": 0, "output": ""}


@pytest.mark.asyncio
async def test_layer1_directory_deliverable_ok():
    bridge = FakeBridge(dirs={"/app/files/": ["memo.pdf", "calc.xlsx"]})
    report = await run_layer1(bridge, [{"path": "/app/files/"}])
    assert report.passed is True
    assert "/app/files/" in report.checked_files
    assert report.zero_score_risks == []


@pytest.mark.asyncio
async def test_layer1_directory_deliverable_empty_is_risk():
    bridge = FakeBridge(dirs={"/app/files/": []})
    report = await run_layer1(bridge, [{"path": "/app/files/"}])
    assert report.passed is False
    assert any("empty" in r for r in report.zero_score_risks)


@pytest.mark.asyncio
async def test_layer1_directory_deliverable_missing_is_risk():
    bridge = FakeBridge(dirs={})
    report = await run_layer1(bridge, [{"path": "/filesystem/"}])
    assert report.passed is False
    assert any("missing" in r for r in report.zero_score_risks)


class FakeLLM:
    def __init__(self, text):
        self.text = text

    async def chat(self, messages):
        return ChatResult(text=self.text)


@pytest.mark.asyncio
async def test_layer2_bare_pass_line_is_pass():
    layer2 = await run_layer2(
        FakeLLM("PASS\nAll constraints verified with numbers."),
        "do the task", "hard: x", Layer1Report(),
        "",
    )
    assert layer2["verdict"] == "PASS"


@pytest.mark.asyncio
async def test_layer2_no_verdict_no_hard_fail_is_pass_with_note():
    layer2 = await run_layer2(
        FakeLLM("[OBJECTIVE-GAP] cost: trim margin\n[RUBRIC-GAP] memo: missing citation\n"),
        "do the task", "hard: x", Layer1Report(),
        "",
    )
    assert layer2["verdict"] == "PASS (no explicit verdict line)"
    assert len(layer2["findings"]) == 2


@pytest.mark.asyncio
async def test_layer2_no_verdict_with_hard_fail_stays_unknown():
    layer2 = await run_layer2(
        FakeLLM("[HARD-FAIL] cost: D/C 1.2 > 1.0 -> fix\n"),
        "do the task", "hard: x", Layer1Report(),
        "",
    )
    assert layer2["verdict"] == "UNKNOWN"


@pytest.mark.asyncio
async def test_layer2_explicit_verdict_still_wins():
    layer2 = await run_layer2(
        FakeLLM("[HARD-FAIL] cost: D/C 1.2 > 1.0 -> fix\nVERDICT: FAIL (1 hard failures)\n"),
        "do the task", "hard: x", Layer1Report(),
        "",
    )
    assert layer2["verdict"] == "FAIL (1 hard failures)"
