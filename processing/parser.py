"""Document text extraction handling real-world edge cases cleanly:

- PDF: rejects encrypted, corrupt, and image-only/scanned PDFs without crashing sync
- DOCX: extracts paragraphs and table cells via python-docx
- TXT / MD / exported Google Docs: decodes UTF-8-sig with fallback to cp1252 / latin-1
- Empty files & unsupported MIME types: raises SkipDocumentError with a clear reason code
"""

from __future__ import annotations

import io
import re
from pathlib import Path

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT_MIMES = {"text/plain", "text/markdown", "text/csv"}


class SkipDocumentError(Exception):
    """Raised when a file should be safely skipped rather than aborting sync."""

    def __init__(self, reason: str, message: str):
        self.reason = reason
        self.message = message
        super().__init__(f"{reason}: {message}")


def _extract_pdf(content: bytes) -> str:
    import pymupdf

    if not content.startswith(b"%PDF"):
        raise SkipDocumentError("corrupt_pdf", "Missing %PDF header (corrupt or invalid PDF)")

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as e:
        raise SkipDocumentError("corrupt_pdf", f"Could not open PDF: {e}")

    try:
        if doc.needs_pass:
            raise SkipDocumentError("encrypted_pdf", "PDF is password-protected/encrypted")
        if doc.page_count == 0:
            raise SkipDocumentError("empty_file", "PDF has 0 pages")

        parts: list[str] = []
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if text:
                parts.append(f"[Page {idx}]\n{text}")
    except SkipDocumentError:
        raise
    except Exception as e:
        raise SkipDocumentError("corrupt_pdf", f"Error reading PDF pages: {e}")
    finally:
        doc.close()

    full_text = "\n\n".join(parts).strip()
    non_header_chars = len(re.sub(r"\[Page \d+\]|\s+", "", full_text))
    if non_header_chars < 20:
        raise SkipDocumentError(
            "scanned_no_text",
            "No extractable text found (likely scanned/image-only PDF; OCR not enabled)",
        )
    return full_text


def _extract_docx(content: bytes) -> str:
    import docx

    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as e:
        raise SkipDocumentError("corrupt_docx", f"Could not open DOCX: {e}")

    parts: list[str] = []
    for p in document.paragraphs:
        t = p.text.strip()
        if t:
            parts.append(t)
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts).strip()


def _extract_text_bytes(content: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = content.decode(enc)
            if enc != "utf-8-sig" and "\ufffd" in text:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace")


def extract_text(content: bytes, mime_type: str, file_name: str) -> str:
    if not content or len(content) == 0:
        raise SkipDocumentError("empty_file", f"{file_name} is empty (0 bytes)")

    ext = Path(file_name).suffix.lower()

    if mime_type == PDF_MIME or ext == ".pdf":
        text = _extract_pdf(content)
    elif mime_type == DOCX_MIME or ext == ".docx":
        text = _extract_docx(content)
    elif mime_type in TEXT_MIMES or mime_type.startswith("text/") or ext in {".txt", ".md", ".csv"}:
        text = _extract_text_bytes(content)
    else:
        raise SkipDocumentError(
            "unsupported_type",
            f"Unsupported MIME type '{mime_type}' for {file_name}",
        )

    if not text or not text.strip():
        raise SkipDocumentError("empty_file", f"{file_name} contains no readable text")
    return text
