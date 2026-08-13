"""Leadoff document extraction. No network."""

from __future__ import annotations

import zipfile

import pytest

from pipeline.documents import extract_text

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _write_docx(path, paragraphs):
    body = "".join(
        "<w:p>" + "".join(f"<w:r><w:t>{run}</w:t></w:r>" for run in runs) + "</w:p>"
        for runs in paragraphs
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "word/document.xml",
            f'<?xml version="1.0"?><w:document xmlns:w="{_W}"><w:body>{body}</w:body></w:document>',
        )


def test_markdown_formatting_is_stripped(tmp_path):
    p = tmp_path / "a.md"
    p.write_text(
        "# The most powerful imperialist force\n\n"
        "You can call it a **multipolar world** if you wish\n\n"
        "> \"It is precisely the international strength of the United States\"\n\n"
        "* In 1928, Leon Trotsky wrote\n"
        "- see [the programme](http://example.com)\n",
        encoding="utf-8",
    )
    text = extract_text(p)
    for marker in ("#", "**", ">", "* ", "](", "http"):
        assert marker not in text
    assert "multipolar world" in text
    assert "Leon Trotsky" in text
    assert "the programme" in text  # link label survives, target does not


def test_typographic_punctuation_folded(tmp_path):
    """Smart quotes split what should be one term into two."""
    p = tmp_path / "a.txt"
    p.write_text("the “workers’ state” – a term", encoding="utf-8")
    text = extract_text(p)
    assert "“" not in text and "’" not in text and "–" not in text
    assert "workers' state" in text


def test_bom_is_stripped(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("﻿The Epstein class exposed".encode("utf-8"))
    assert extract_text(p).startswith("The Epstein")


def test_docx_paragraphs(tmp_path):
    p = tmp_path / "a.docx"
    _write_docx(p, [["Notes for Lenin and Trotsky lead-off"], ["Introduction"]])
    text = extract_text(p)
    assert "Notes for Lenin and Trotsky lead-off" in text
    assert "Introduction" in text


def test_docx_runs_rejoin_without_spaces(tmp_path):
    """Word splits runs wherever formatting changes, often mid-word. Joining
    with a space would turn `Comintern` into `Com intern` and lose the term."""
    p = tmp_path / "a.docx"
    _write_docx(p, [["Com", "intern"]])
    assert "Comintern" in extract_text(p)


def test_blank_paragraphs_dropped(tmp_path):
    p = tmp_path / "a.docx"
    _write_docx(p, [["One"], ["   "], ["Two"]])
    assert extract_text(p) == "One\n\nTwo"


def test_unsupported_format_names_what_it_wanted(tmp_path):
    p = tmp_path / "a.rtf"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported leadoff format"):
        extract_text(p)
