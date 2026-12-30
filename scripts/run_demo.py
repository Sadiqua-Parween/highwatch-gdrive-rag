"""Reproduces full live RAG evaluation on nimbus_sample_data with real Ollama models:

1. Copies nimbus_sample_data/drive_upload into a temp folder (never modifies original).
2. Runs initial sync and prints added + skipped files.
3. Runs all 11 sample questions from nimbus_sample_data/README.txt.
4. Applies sync_changes/ (EDIT Refund_Policy, RENAME IT_Security_SOP, DELETE Leave_Policy).
5. Runs incremental sync and re-asks the affected questions.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from api.service import RAGService
from connectors.local import LocalFolderConnector

NIMBUS = Path("/Users/sadiquaparween/Desktop/nimbus_sample_data")

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        work_drive = tmp_path / "drive_upload"
        shutil.copytree(NIMBUS / "drive_upload", work_drive)

        svc = RAGService(
            state_file=tmp_path / "data" / "sync_state.json",
            raw_docs_dir=tmp_path / "data" / "raw_docs",
        )
        # Ensure FAISS store stays isolated inside temp dir
        from search.faiss_store import FaissVectorStore

        svc.store = FaissVectorStore(tmp_path / "data" / "faiss")
        conn = LocalFolderConnector(str(work_drive))

        print("=== INITIAL SYNC ===")
        s1 = svc.sync(connector=conn)
        print(
            f"added={len(s1['added'])} updated={len(s1['updated'])} "
            f"renamed={len(s1['renamed'])} deleted={len(s1['deleted'])} "
            f"unchanged={s1['unchanged']} chunks={s1['total_chunks']} time={s1['duration_ms']}ms"
        )
        print("skipped:", [(x["file_name"], x["reason"]) for x in s1["skipped"]])

        print("\n=== ALL 11 SAMPLE QUESTIONS (BEFORE sync_changes) ===")
        for q in QUESTIONS:
            r = svc.ask(query=q)
            print(f"\nQ: {q}")
            print(f"  top_score={r['top_score']} grounded={r['grounded']} sources={r['sources']}")
            print(f"  A: {r['answer']}")

        print("\n=== APPLYING sync_changes/INSTRUCTIONS.txt ===")
        refund_path = work_drive / "Policies" / "Refund_Policy.pdf"
        with open(refund_path, "wb") as f:
            f.write((NIMBUS / "sync_changes" / "Refund_Policy.pdf").read_bytes())
        # Ensure mtime advances even on fast FS
        import os

        now = time.time() + 2
        os.utime(refund_path, (now, now))
        (work_drive / "SOPs" / "IT_Security_SOP.txt").rename(work_drive / "SOPs" / "SOP-SEC-014.txt")
        (work_drive / "HR" / "Leave_Policy.docx").unlink()

        s2 = svc.sync(connector=conn)
        print(
            f"added={s2['added']} updated={s2['updated']} "
            f"renamed={s2['renamed']} deleted={s2['deleted']} "
            f"unchanged={s2['unchanged']} chunks={s2['total_chunks']} time={s2['duration_ms']}ms"
        )

        print("\n=== AFFECTED QUESTIONS (AFTER sync_changes) ===")
        for q in [
            "What is our refund policy?",
            "What does SOP-SEC-014 cover?",
            "How many earned leaves does an intern get?",
        ]:
            r = svc.ask(query=q)
            print(f"\nQ: {q}")
            print(f"  top_score={r['top_score']} grounded={r['grounded']} sources={r['sources']}")
            print(f"  A: {r['answer']}")

        print("\n=== CACHE & METADATA FILTER DEMO ===")
        r_first = svc.ask(query="When are supplier deliveries?")
        r_second = svc.ask(query="When are supplier deliveries?")
        print(f"cache test: first.cached={r_first['cached']} second.cached={r_second['cached']}")
        r_caf = svc.ask(query="What is served on Fridays?", filters={"file_name": "Cafeteria_Notice_latin1.txt"})
        print(f"latin1 filter test: sources={r_caf['sources']} A={r_caf['answer']}")


if __name__ == "__main__":
    main()
