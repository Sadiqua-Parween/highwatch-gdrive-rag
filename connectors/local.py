"""Local directory connector mirroring the Google Drive connector contract.

Useful for offline testing, CI, and reproducing incremental sync (edit/rename/delete)
using the nimbus_sample_data folder without requiring cloud credentials.
"""

from __future__ import annotations

import hashlib
import mimetypes
from datetime import datetime, timezone
from pathlib import Path

from .base import BaseConnector, FetchedDocument, RemoteFileMeta

EXTRA_MIMES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


class LocalFolderConnector(BaseConnector):
    def __init__(self, root_dir: str, source_label: str = "gdrive_local"):
        self.root = Path(root_dir).expanduser().resolve()
        if not self.root.exists() or not self.root.is_dir():
            raise ValueError(f"Local data directory does not exist: {self.root}")
        self.source_label = source_label
        self._id_to_path: dict[str, Path] = {}

    def _stable_id(self, path: Path) -> str:
        # Use OS inode when available so renaming a file preserves doc_id like Google Drive!
        st = path.stat()
        raw = f"{st.st_dev}:{st.st_ino}"
        return "local_" + hashlib.sha1(raw.encode()).hexdigest()[:16]

    def list_files(self) -> list[RemoteFileMeta]:
        files: list[RemoteFileMeta] = []
        self._id_to_path.clear()

        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            rel = p.relative_to(self.root)
            folder = str(rel.parent) if str(rel.parent) != "." else ""
            st = p.stat()
            doc_id = self._stable_id(p)
            self._id_to_path[doc_id] = p

            mime = EXTRA_MIMES.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            mod_iso = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            md5 = hashlib.md5(p.read_bytes()).hexdigest()

            files.append(
                RemoteFileMeta(
                    doc_id=doc_id,
                    file_name=p.name,
                    mime_type=mime,
                    modified_time=mod_iso,
                    folder_path=folder,
                    md5_checksum=md5,
                    source=self.source_label,
                    size_bytes=st.st_size,
                )
            )
        return files

    def fetch_file(self, meta: RemoteFileMeta) -> FetchedDocument:
        path = self._id_to_path.get(meta.doc_id)
        if path is None or not path.exists():
            raise FileNotFoundError(f"File not found for doc_id={meta.doc_id} ({meta.file_name})")
        return FetchedDocument(
            meta=meta,
            content=path.read_bytes(),
            exported_mime_type=meta.mime_type,
        )
