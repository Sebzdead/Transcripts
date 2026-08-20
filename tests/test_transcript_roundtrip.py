"""S4 import: the round trip that carries your edits back onto real timestamps.

Everything downstream inherits whatever this gets wrong, and it is the only
place a human touches the archive -- so the destructive cases matter more than
the happy path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from pipeline import db
from pipeline.ingest import Talk
from pipeline.transcript import (
    TranscriptError,
    export,
    format_line,
    import_transcript,
    read_transcript,
)


@dataclass(frozen=True)
class _Settings:
    out_dir: Path


SENTENCES = [
    (0, "Okay, welcome everyone.", 0.0, 2.0, "S1", "en"),
    (1, "This is the second day.", 2.5, 5.0, "S1", "en"),
    (2, "Hay stalinistas que dicen.", 5.5, 8.0, "S8", "es"),
    (3, "There are Stalinists who say.", 8.5, 11.0, "S9", "en"),
    (4, "My name is Jola.", 11.5, 14.0, "S1", "en"),
]


@pytest.fixture()
def env(tmp_path):
    con = db.connect(tmp_path / "a.db")
    con.execute(
        "INSERT INTO videos (slug, title, source_path, audio_path, audio_sha256,"
        " duration_s, created_at) VALUES ('pilot','Pilot','../Finished/P.mp4',"
        " 'work/p.flac', ?, 14.0, ?)", ("a" * 64, db.now()),
    )
    vid = con.execute("SELECT id FROM videos").fetchone()["id"]
    con.executemany(
        "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s, speaker, lang)"
        " VALUES (?,?,?,?,?,?,?)",
        [(vid, i, t, a, b, s, l) for i, t, a, b, s, l in SENTENCES],
    )
    settings = _Settings(out_dir=tmp_path / "out")
    talk = Talk(slug="pilot", title="Pilot", source=Path("x"), leadoff=None)
    export(con, talk, settings)
    yield con, talk, settings, tmp_path / "out" / "pilot" / "transcript.md"
    con.close()


def _rewrite(path: Path, fn):
    path.write_text("\n".join(fn(path.read_text(encoding="utf-8").splitlines())) + "\n",
                    encoding="utf-8")


def _texts(con):
    return {
        r["idx"]: (r["edited_text"] if r["edited_text"] is not None else r["asr_text"],
                   r["excluded"])
        for r in con.execute("SELECT idx, asr_text, edited_text, excluded FROM sentences")
    }


# --------------------------------------------------------------------------- #
# The two supported operations
# --------------------------------------------------------------------------- #


def test_unedited_file_is_a_no_op(env):
    con, talk, settings, path = env
    r = import_transcript(con, talk, settings)
    assert (r.edited, r.excluded, r.restored) == (0, 0, 0)
    assert r.unchanged == len(SENTENCES)


def test_rewrite_lands_on_the_right_sentence(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l.replace("My name is Jola.", "My name is Yola.") for l in ls])
    r = import_transcript(con, talk, settings)
    assert r.edited == 1
    assert _texts(con)[4][0] == "My name is Yola."


def test_rewrite_preserves_timing(env):
    """The whole reason for the prefix: an edit must not move the sentence."""
    con, talk, settings, path = env
    before = con.execute("SELECT start_s, end_s FROM sentences WHERE idx=4").fetchone()
    _rewrite(path, lambda ls: [l.replace("Jola", "Yola") for l in ls])
    import_transcript(con, talk, settings)
    after = con.execute("SELECT start_s, end_s FROM sentences WHERE idx=4").fetchone()
    assert (after["start_s"], after["end_s"]) == (before["start_s"], before["end_s"])


def test_asr_text_is_never_mutated(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l.replace("Jola", "Yola") for l in ls])
    import_transcript(con, talk, settings)
    row = con.execute("SELECT asr_text, edited_text FROM sentences WHERE idx=4").fetchone()
    assert row["asr_text"] == "My name is Jola."
    assert row["edited_text"] == "My name is Yola."


def test_deleting_a_line_excludes_but_keeps_the_row(env):
    """Deletion must stay auditable and reversible -- the timing is the only
    copy we have."""
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l for l in ls if "[0002]" not in l])
    r = import_transcript(con, talk, settings)
    assert r.excluded == 1
    text, excluded = _texts(con)[2]
    assert excluded == 1
    assert text == "Hay stalinistas que dicen."
    assert con.execute("SELECT start_s FROM sentences WHERE idx=2").fetchone()[0] == 5.5


def test_restoring_a_deleted_line_un_excludes_it(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l for l in ls if "[0002]" not in l])
    import_transcript(con, talk, settings)
    export(con, talk, settings)          # excluded lines drop out of the file
    assert "[0002]" not in path.read_text(encoding="utf-8")
    _rewrite(path, lambda ls: ls + [format_line(2, 5.5, "S8", "es", "Hay stalinistas que dicen.")])
    r = import_transcript(con, talk, settings)
    assert r.restored == 1
    assert _texts(con)[2][1] == 0


def test_reverting_an_edit_clears_the_override(env):
    """Restoring the original text should clear edited_text, not store a copy --
    otherwise the cache key differs from a never-edited sentence."""
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l.replace("Jola", "Yola") for l in ls])
    import_transcript(con, talk, settings)
    _rewrite(path, lambda ls: [l.replace("Yola", "Jola") for l in ls])
    import_transcript(con, talk, settings)
    assert con.execute("SELECT edited_text FROM sentences WHERE idx=4").fetchone()[0] is None


# --------------------------------------------------------------------------- #
# The operations that must fail loudly
# --------------------------------------------------------------------------- #


def test_split_via_duplicate_prefix_is_rejected(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: ls + [format_line(4, 11.5, "S1", "en", "second half")])
    with pytest.raises(TranscriptError, match="already appeared on line"):
        import_transcript(con, talk, settings)


def test_split_via_bare_line_is_rejected(env):
    """A new line typed without a prefix has no timestamp to attach to. Silently
    ignoring it would drop whatever was typed."""
    con, talk, settings, path = env
    _rewrite(path, lambda ls: ls + ["and this is the rest of the sentence"])
    with pytest.raises(TranscriptError, match="not a transcript line"):
        import_transcript(con, talk, settings)


def test_unknown_id_is_rejected(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: ls + [format_line(999, 20.0, "S1", "en", "invented")])
    with pytest.raises(TranscriptError, match="not in this talk"):
        import_transcript(con, talk, settings)


def test_nothing_is_written_when_the_file_is_rejected(env):
    """A rejected import must be a no-op, not a partial application."""
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l.replace("Jola", "Yola") for l in ls]
             + ["a bare line that will be rejected"])
    with pytest.raises(TranscriptError):
        import_transcript(con, talk, settings)
    assert _texts(con)[4][0] == "My name is Jola."


def test_all_problems_reported_at_once(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: ls + ["bare line one", "bare line two"])
    with pytest.raises(TranscriptError, match="2 problem"):
        import_transcript(con, talk, settings)


def test_header_prose_is_not_mistaken_for_content(env):
    """The instructions live in the same file, and one of the header lines
    contains a `|`. Parsing those as sentences would inject the document's own
    text into the archive."""
    con, talk, settings, path = env
    r = import_transcript(con, talk, settings)
    assert r.unchanged == len(SENTENCES)


def test_dry_run_changes_nothing(env):
    con, talk, settings, path = env
    _rewrite(path, lambda ls: [l.replace("Jola", "Yola") for l in ls])
    r = import_transcript(con, talk, settings, dry_run=True)
    assert r.edited == 1
    assert _texts(con)[4][0] == "My name is Jola."


# --------------------------------------------------------------------------- #
# Parsing details
# --------------------------------------------------------------------------- #


def test_read_transcript_reports_duplicate_line_numbers(tmp_path):
    p = tmp_path / "t.md"
    p.write_text("\n".join([
        format_line(0, 0, "S1", "en", "one"),
        format_line(0, 0, "S1", "en", "duplicate"),
    ]) + "\n", encoding="utf-8")
    _, problems = read_transcript(p)
    assert len(problems) == 1 and "line 2" in problems[0]


def test_blank_lines_below_the_body_are_fine(tmp_path):
    p = tmp_path / "t.md"
    p.write_text(format_line(0, 0, "S1", "en", "one") + "\n\n\n", encoding="utf-8")
    by_idx, problems = read_transcript(p)
    assert problems == [] and len(by_idx) == 1


# --------------------------------------------------------------------------- #
# Interaction with S2b corrections -- edited > corrected > asr
# --------------------------------------------------------------------------- #


@pytest.fixture()
def corrected(env):
    """The pilot with sentence 0 machine-corrected, re-exported."""
    con, talk, settings, path = env
    con.execute(
        "UPDATE sentences SET corrected_text = 'Okay, welcome comrades.' WHERE idx = 0"
    )
    export(con, talk, settings)
    return con, talk, settings, path


def _edited(con, idx=0):
    return con.execute(
        "SELECT edited_text FROM sentences WHERE idx = ?", (idx,)
    ).fetchone()["edited_text"]


def test_export_shows_the_corrected_text(corrected):
    _, _, _, path = corrected
    assert "Okay, welcome comrades." in path.read_text(encoding="utf-8")


def test_accepting_a_correction_is_not_recorded_as_a_human_edit(corrected):
    """Otherwise every corrected sentence looks hand-touched forever, and the
    correction could never be withdrawn."""
    con, talk, settings, _ = corrected
    result = import_transcript(con, talk, settings)
    assert result.edited == 0
    assert _edited(con) is None


def test_editing_a_corrected_line_still_registers(corrected):
    con, talk, settings, path = corrected
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "Okay, welcome comrades.", "Okay, welcome back comrades."
        ),
        encoding="utf-8",
    )
    result = import_transcript(con, talk, settings)
    assert result.edited == 1
    assert _edited(con) == "Okay, welcome back comrades."


def test_reverting_a_correction_by_hand_is_an_edit(corrected):
    """Typing the raw ASR text back is a decision to override the rule, so it
    must be stored -- not mistaken for 'unchanged'."""
    con, talk, settings, path = corrected
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "Okay, welcome comrades.", "Okay, welcome everyone."
        ),
        encoding="utf-8",
    )
    result = import_transcript(con, talk, settings)
    assert result.edited == 1
    assert _edited(con) == "Okay, welcome everyone."
