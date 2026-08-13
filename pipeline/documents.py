"""Plain text out of leadoff documents.

A Leadoff Document is the speaker's prepared notes -- markdown, docx, pdf or
plain text. It is never aligned to audio (the speaker departs from it freely);
its only job is to be the densest available source of Glossary Terms.

Extraction is deliberately lossy about formatting and careful about words: a
mangled heading costs nothing, a dropped proper noun costs a glossary entry.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree

__all__ = ["extract_text", "SUPPORTED_SUFFIXES"]

SUPPORTED_SUFFIXES = frozenset({".md", ".txt", ".docx", ".pdf"})

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_text(path: Path | str) -> str:
    """Return the document's prose, formatting stripped."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"{p.name}: unsupported leadoff format {suffix!r}; "
            f"expected one of {sorted(SUPPORTED_SUFFIXES)}"
        )
    if suffix == ".md":
        return _normalise(_strip_markdown(p.read_text(encoding="utf-8-sig")))
    if suffix == ".txt":
        return _normalise(p.read_text(encoding="utf-8-sig"))
    if suffix == ".docx":
        return _normalise(_read_docx(p))
    return _normalise(_read_pdf(p))


# --------------------------------------------------------------------------- #
# Per-format readers
# --------------------------------------------------------------------------- #


def _read_docx(path: Path) -> str:
    """Read a .docx without a dependency -- it is a zip holding one XML part."""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    paragraphs: list[str] = []
    for para in root.iter(f"{_W_NS}p"):
        # Runs split mid-word wherever formatting changes, so join with no
        # separator and let the paragraph be the unit.
        text = "".join(node.text or "" for node in para.iter(f"{_W_NS}t"))
        if text.strip():
            paragraphs.append(text.strip())
    return "\n\n".join(paragraphs)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

_MD_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^```.*?^```", re.M | re.S), ""),        # fenced code
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),            # images
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),        # links -> label
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),         # headings
    (re.compile(r"^\s{0,3}>\s?", re.M), ""),              # blockquotes
    (re.compile(r"^\s{0,3}[-*+]\s+", re.M), ""),          # bullets
    (re.compile(r"^\s{0,3}\d+[.)]\s+", re.M), ""),        # numbered
    (re.compile(r"^\s{0,3}([-*_])\s*(?:\1\s*){2,}$", re.M), ""),  # rules
    (re.compile(r"(\*\*|__|\*|_|`)"), ""),                # emphasis, inline code
)


def _strip_markdown(text: str) -> str:
    for pattern, replacement in _MD_RULES:
        text = pattern.sub(replacement, text)
    return text


def _normalise(text: str) -> str:
    """Collapse whitespace and repair the punctuation these documents arrive with.

    Word and PDF both emit typographic quotes and non-breaking spaces. Left in
    place they split what should be one Glossary Term into two, so they are
    folded to their ASCII equivalents before any term extraction sees them.
    """
    text = unicodedata.normalize("NFC", text)
    for bad, good in (
        (" ", " "), ("‘", "'"), ("’", "'"),
        ("“", '"'), ("”", '"'), ("–", "-"), ("—", "--"),
        ("﻿", ""), ("​", ""),
    ):
        text = text.replace(bad, good)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()
