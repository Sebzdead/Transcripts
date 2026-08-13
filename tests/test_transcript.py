"""S3 transcript line format. The round trip this protects is the only human
gate in the pipeline, so the prefix has to survive everything an editor does."""

from __future__ import annotations

import pytest

from pipeline.transcript import format_line, parse_line


def test_round_trip():
    line = format_line(41, 4060.0, "S8", "es", "Hay stalinistas que dicen")
    parsed = parse_line(line)
    assert parsed is not None
    assert parsed.idx == 41
    assert parsed.speaker == "S8"
    assert parsed.lang == "es"
    assert parsed.text == "Hay stalinistas que dicen"


def test_timestamp_rendering():
    assert format_line(0, 0, "S1", "en", "x").startswith("[0000] 0:00:00 ")
    assert format_line(1, 4060, "S1", "en", "x").startswith("[0001] 1:07:40 ")
    assert format_line(2, 3599, "S1", "en", "x").startswith("[0002] 0:59:59 ")


def test_id_is_zero_padded_and_sorts():
    lines = [format_line(i, 0, "S1", "en", "x") for i in (2, 10, 100)]
    assert sorted(lines) == lines


def test_text_containing_the_delimiter_survives():
    """Only the first delimiter separates prefix from text."""
    parsed = parse_line(format_line(1, 0, "S1", "en", "either | or | both"))
    assert parsed.text == "either | or | both"


def test_edited_text_is_recovered():
    """The whole point: you rewrite what follows the delimiter and the id still
    puts it back on the right timestamp."""
    original = format_line(41, 4060.0, "S8", "en", "Teh Comintern")
    edited = original.replace("Teh Comintern", "The Comintern")
    parsed = parse_line(edited)
    assert parsed.idx == 41 and parsed.text == "The Comintern"


def test_trailing_whitespace_tolerated():
    assert parse_line(format_line(1, 0, "S1", "en", "text") + "   \n").text == "text"


def test_extra_spacing_after_delimiter_tolerated():
    assert parse_line("[0001] 0:00:00 S1 en |     spaced out").text == "spaced out"


def test_missing_speaker_renders_a_placeholder():
    assert parse_line(format_line(1, 0, None, "en", "x")).speaker == "--"


@pytest.mark.parametrize("line", [
    "",
    "# Multipolarity",
    "- **Edit only what follows the `|`.**",
    "---",
    "1,766 sentences | 150 min | 1,626 en",   # header stat line contains a pipe
    "[0041] no timestamp here | text",
    "0041 1:07:40 S8 es | missing brackets",
])
def test_non_transcript_lines_are_not_parsed(line):
    """Prose, headings and the stats line all share the file. Misreading one as
    a sentence would inject the document's own instructions into the archive."""
    assert parse_line(line) is None


def test_three_letter_language_codes_parse():
    assert parse_line(format_line(1, 0, "S1", "cmn", "x")).lang == "cmn"


def test_empty_text_parses_as_empty_not_none():
    """A line emptied of text is not the same as a deleted line -- one is an
    edit, the other is an exclusion, and they must not be confused."""
    parsed = parse_line("[0001] 0:00:00 S1 en | ")
    assert parsed is not None and parsed.text == ""
