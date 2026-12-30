"""End-to-end tests covering nimbus_sample_data edge cases and incremental sync lifecycle."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from api.llm import FakeLLM
from api.service import RAGService
from connectors.local import LocalFolderConnector
from embedding.embedder import FakeEmbedder
from processing.parser import SkipDocumentError, extract_text
from search.faiss_store import FaissVectorStore

NIMBUS_DIR = Path("/Users/sadiquaparween/Desktop/nimbus_sample_data")


def _make_service(tmp_path: Path) -> RAGService:
    return RAGService(
        embedder=FakeEmbedder(dim=256),
        store=FaissVectorStore(tmp_path / "faiss"),
        llm=FakeLLM(),
        state_file=tmp_path / "sync_state.json",
        raw_docs_dir=tmp_path / "raw_docs",
        min_sim=0.1,
    )


def test_latin1_decoding_preserves_accents():
    path = NIMBUS_DIR / "drive_upload" / "Edge_Cases" / "Cafeteria_Notice_latin1.txt"
    text = extract_text(path.read_bytes(), "text/plain", path.name)
    assert "Café" in text
    assert "crème brûlée" in text
    assert "£2" in text


@pytest.mark.parametrize(
    "rel_path,mime,expected_reason",
    [
        ("Edge_Cases/Office_Photo.png", "image/png", "unsupported_type"),
        ("Edge_Cases/Empty_Notes.txt", "text/plain", "empty_file"),
        ("Edge_Cases/Corrupt_Report.pdf", "application/pdf", "corrupt_pdf"),
        ("Edge_Cases/Board_Minutes_Locked.pdf", "application/pdf", "encrypted_pdf"),
        ("Edge_Cases/Vendor_Agreement_Scanned.pdf", "application/pdf", "scanned_no_text"),
    ],
)
def test_edge_case_files_skipped_cleanly(rel_path: str, mime: str, expected_reason: str):
    path = NIMBUS_DIR / "drive_upload" / rel_path
    with pytest.raises(SkipDocumentError) as exc:
        extract_text(path.read_bytes(), mime, path.name)
    assert exc.value.reason == expected_reason


def test_full_incremental_sync_edit_rename_delete(tmp_path: Path):
    work_drive = tmp_path / "drive"
    shutil.copytree(NIMBUS_DIR / "drive_upload", work_drive)
    svc = _make_service(tmp_path / "data")
    conn = LocalFolderConnector(str(work_drive))

    # 1. Initial sync (16 total files: 11 valid, 5 skipped edge cases)
    res1 = svc.sync(connector=conn)
    assert res1["total_documents"] == 11
    assert len(res1["added"]) == 11
    assert len(res1["skipped"]) == 5
    skip_reasons = {s["file_name"]: s["reason"] for s in res1["skipped"]}
    assert skip_reasons == {
        "Office_Photo.png": "unsupported_type",
        "Empty_Notes.txt": "empty_file",
        "Corrupt_Report.pdf": "corrupt_pdf",
        "Board_Minutes_Locked.pdf": "encrypted_pdf",
        "Vendor_Agreement_Scanned.pdf": "scanned_no_text",
    }

    # 2. Re-sync with no changes -> 0 added/updated/renamed/deleted
    res2 = svc.sync(connector=conn)
    assert res2["added"] == []
    assert res2["updated"] == []
    assert res2["renamed"] == []
    assert res2["deleted"] == []
    assert res2["unchanged"] == 11

    # 3. Simulate sync_changes/INSTRUCTIONS.txt:
    #    - EDIT Refund_Policy.pdf (overwrite in place so inode/doc_id stays the same!)
    import os, time
    target_refund = work_drive / "Policies" / "Refund_Policy.pdf"
    new_refund_bytes = (NIMBUS_DIR / "sync_changes" / "Refund_Policy.pdf").read_bytes()
    with open(target_refund, "wb") as f:
        f.write(new_refund_bytes)
    now = time.time() + 2
    os.utime(target_refund, (now, now))
    #    - RENAME SOPs/IT_Security_SOP.txt -> SOPs/SOP-SEC-014.txt (same inode/doc_id!)
    (work_drive / "SOPs" / "IT_Security_SOP.txt").rename(work_drive / "SOPs" / "SOP-SEC-014.txt")
    #    - DELETE HR/Leave_Policy.docx
    (work_drive / "HR" / "Leave_Policy.docx").unlink()

    res3 = svc.sync(connector=conn)
    assert res3["updated"] == ["Refund_Policy.pdf"]
    assert res3["renamed"] == ["SOP-SEC-014.txt"]
    assert res3["deleted"] == ["Leave_Policy.docx"]
    assert res3["unchanged"] == 8
    assert res3["total_documents"] == 10

    # Verify deleted doc cannot be retrieved anymore
    ask_deleted = svc.ask(query="Leave policy", filters={"file_name": "Leave_Policy.docx"})
    assert ask_deleted["grounded"] is False


def test_access_control_archive_filter_and_caching(tmp_path: Path):
    svc = _make_service(tmp_path / "data")
    conn = LocalFolderConnector(str(NIMBUS_DIR / "drive_upload"))
    svc.sync(connector=conn)

    # Restricted folder excluded by default
    r_default = svc.ask(query="Chief Executive salary compensation")
    assert all(d["access_level"] != "restricted" for d in r_default["source_details"])

    # Explicitly allowing restricted finds Leadership_Compensation.txt
    r_auth = svc.ask(query="Chief Executive salary compensation", include_restricted=True)
    assert "Leadership_Compensation.txt" in r_auth["sources"]

    # Second identical call hits cache
    r_cached = svc.ask(query="Chief Executive salary compensation", include_restricted=True)
    assert r_cached["cached"] is True

    # Archived folder excluded by default
    r_arch = svc.ask(query="refund policy", include_archived=False)
    assert "Refund_Policy_2024.pdf" not in r_arch["sources"]

    # Metadata filtering restricts results to a single file
    r_filt = svc.ask(query="crème brûlée", filters={"file_name": "Cafeteria_Notice_latin1.txt"})
    assert r_filt["sources"] == ["Cafeteria_Notice_latin1.txt"]
