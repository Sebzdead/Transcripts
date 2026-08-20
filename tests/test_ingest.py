"""S0 guards and manifest loading. No ffmpeg, no network."""

from __future__ import annotations

import pytest

from pipeline.ingest import check_is_finished, load_talks, sha256_file


def _manifest(tmp_path, body):
    p = tmp_path / "talks.toml"
    p.write_text(body, encoding="utf-8")
    return p


BASIC = """
[[talk]]
slug = "multipolarity"
title = "Multipolarity"
source = "../Finished/Multipolarity.mp4"
leadoff = "Recordings/Multipolarity/leadoff.md"

[[talk]]
slug = "build-the-rci"
title = "Build the RCI"
source = "../Finished/Build The RCI.mp4"
"""


def test_manifest_loads(tmp_path):
    talks = load_talks(_manifest(tmp_path, BASIC))
    assert [t.slug for t in talks] == ["multipolarity", "build-the-rci"]
    assert talks[0].leadoff is not None
    assert talks[1].leadoff is None


def test_manifest_filters_by_slug(tmp_path):
    talks = load_talks(_manifest(tmp_path, BASIC), slug="build-the-rci")
    assert len(talks) == 1 and talks[0].title == "Build the RCI"


def test_unknown_slug_fails_loudly(tmp_path):
    with pytest.raises(SystemExit, match="no talk with slug"):
        load_talks(_manifest(tmp_path, BASIC), slug="nope")


def test_slug_is_not_derived_from_filename(tmp_path):
    """The Session and its Finished Cut have unrelated names; the mapping is
    declared, never inferred."""
    talks = load_talks(_manifest(tmp_path, BASIC))
    assert talks[1].slug == "build-the-rci"
    assert talks[1].source.name == "Build The RCI.mp4"


# --------------------------------------------------------------------------- #
# The guard that matters
# --------------------------------------------------------------------------- #


def test_accepts_a_source_under_finished(tmp_path):
    finished = tmp_path / "Finished"
    finished.mkdir()
    src = finished / "Talk.mp4"
    src.touch()
    check_is_finished(src, finished, allow_unfinished=False)


def test_refuses_a_session(tmp_path):
    """Ingesting an unspliced Session is the most expensive available mistake:
    a later re-edit invalidates every timestamp in fourteen tracks, silently."""
    finished = tmp_path / "Finished"
    finished.mkdir()
    session = tmp_path / "Main Room"
    session.mkdir()
    src = session / "building_the_rci.mp4"
    src.touch()
    with pytest.raises(SystemExit, match="refusing to ingest"):
        check_is_finished(src, finished, allow_unfinished=False)


def test_override_is_possible_but_warns(tmp_path, capsys):
    finished = tmp_path / "Finished"
    finished.mkdir()
    src = tmp_path / "elsewhere.wav"
    src.touch()
    check_is_finished(src, finished, allow_unfinished=True)
    assert "WARNING" in capsys.readouterr().err


def test_nested_paths_under_finished_are_fine(tmp_path):
    finished = tmp_path / "Finished"
    (finished / "day2").mkdir(parents=True)
    src = finished / "day2" / "Talk.mp4"
    src.touch()
    check_is_finished(src, finished, allow_unfinished=False)


def test_sha256_is_over_content(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same"), b.write_bytes(b"same")
    assert sha256_file(a) == sha256_file(b)
    b.write_bytes(b"different")
    assert sha256_file(a) != sha256_file(b)


# --------------------------------------------------------------------------- #
# Staleness -- a re-cut source must never be silently skipped
# --------------------------------------------------------------------------- #

import os
import time

from pipeline.ingest import Talk, _staleness


class _Row(dict):
    def __getitem__(self, k):  # sqlite3.Row-like access
        return dict.__getitem__(self, k)


def _pair(tmp_path, *, source_name="cut.mp4"):
    src = tmp_path / source_name
    src.write_bytes(b"source")
    dest = tmp_path / "talk.flac"
    dest.write_bytes(b"flac")
    # Make the FLAC unambiguously newer than the source.
    os.utime(src, (1_000_000, 1_000_000))
    os.utime(dest, (2_000_000, 2_000_000))
    talk = Talk(slug="talk", title="T", source=src, leadoff=None)
    return talk, dest, _Row(source_path=str(src))


def test_unchanged_source_is_not_stale(tmp_path):
    talk, dest, row = _pair(tmp_path)
    assert _staleness(talk, dest, row) is None


def test_recut_source_is_stale(tmp_path):
    """The bug this exists for: comparing the extracted FLAC to the database
    only proves the FLAC has not rotted. Re-cutting the video left the old
    audio in place, ingest reported 'nothing to do', and I1 never fired."""
    talk, dest, row = _pair(tmp_path)
    os.utime(talk.source, (3_000_000, 3_000_000))
    assert _staleness(talk, dest, row) == "source is newer than the extracted audio"


def test_moved_source_is_stale(tmp_path):
    talk, dest, row = _pair(tmp_path)
    moved = Talk(slug="talk", title="T", source=tmp_path / "other.mp4", leadoff=None)
    (tmp_path / "other.mp4").write_bytes(b"source")
    assert _staleness(moved, dest, row).startswith("source moved to")
