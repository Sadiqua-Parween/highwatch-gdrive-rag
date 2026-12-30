"""Text cleaning and normalization before chunking."""

from __future__ import annotations

import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize unicode, line endings, control characters, and excessive whitespace."""
    # NFC preserves accents cleanly (e.g. Café, crème brûlée, £2)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars (keep newline and tab)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse horizontal spaces per line and strip trailing spaces
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    # Collapse 3+ consecutive blank lines down to 1 blank line
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
