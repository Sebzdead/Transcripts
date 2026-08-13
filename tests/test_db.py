"""Schema round-trip and constraint tests. No API keys, no network."""

from __future__ import annotations

import sqlite3

import pytest

from pipeline.db import SCHEMA_VERSION, connect, migrate, now


@pytest.fixture()
def con(tmp_path):
    c = connect(tmp_path / "test.db")
    yield c
    c.close()


def _video(con, slug="pilot"):
    cur = con.execute(
        "INSERT INTO videos (slug, title, source_path, audio_path, audio_sha256,"
        " duration_s, created_at) VALUES (?,?,?,?,?,?,?)",
        (slug, "Pilot", "../Finished/P.mp4", "work/p.flac", "a" * 64, 8980.48, now()),
    )
    return cur.lastrowid


def _sentence(con, video_id, idx=0, lang="en"):
    cur = con.execute(
        "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s, lang)"
        " VALUES (?,?,?,?,?,?)",
        (video_id, idx, "Comrades.", 1.0, 2.0, lang),
    )
    return cur.lastrowid


def test_schema_version_set(con):
    assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_migrate_is_idempotent(con):
    assert migrate(con) == SCHEMA_VERSION
    assert migrate(con) == SCHEMA_VERSION


def test_wal_enabled(con):
    assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_foreign_keys_enforced(con):
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(
            "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s, lang)"
            " VALUES (999, 0, 'x', 0, 1, 'en')"
        )


def test_uploads_table_is_gone(con):
    """S9 was cut; the table must not come back with the spec."""
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "uploads" not in names


def test_expected_tables_exist(con):
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "videos", "asr_jobs", "words", "sentences", "translations",
        "translation_cache", "glossary", "glossary_renderings",
        "cue_runs", "violations",
    } <= names


def test_slug_is_unique(con):
    _video(con, "same")
    with pytest.raises(sqlite3.IntegrityError):
        _video(con, "same")


def test_sentence_idx_unique_per_video(con):
    vid = _video(con)
    _sentence(con, vid, 0)
    with pytest.raises(sqlite3.IntegrityError):
        _sentence(con, vid, 0)


def test_one_translation_per_sentence_per_language(con):
    vid = _video(con)
    sid = _sentence(con, vid)
    args = (sid, "de", "Genossen.", "k" * 64, "deepseek-v4-flash", "p1", "g1", "ok", now())
    con.execute(
        "INSERT INTO translations (sentence_id, lang, text, cache_key, model,"
        " prompt_version, glossary_version, status, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)", args,
    )
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(
            "INSERT INTO translations (sentence_id, lang, text, cache_key, model,"
            " prompt_version, glossary_version, status, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)", args,
        )


def test_approved_at_defaults_null(con):
    """I2 hangs off this: a freshly ingested talk is not approved."""
    vid = _video(con)
    row = con.execute("SELECT approved_at FROM videos WHERE id=?", (vid,)).fetchone()
    assert row["approved_at"] is None


def test_sentence_lang_is_required(con):
    """Spanish is a language now, not a flag -- so every sentence must carry one."""
    vid = _video(con)
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(
            "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s)"
            " VALUES (?,0,'x',0,1)", (vid,),
        )


def test_word_carries_language(con):
    """The bilingual pack tags each word; segmentation needs it to split on
    language change."""
    vid = _video(con)
    con.execute(
        "INSERT INTO words (video_id, idx, text, start_s, end_s, language)"
        " VALUES (?,0,'Compañeros',1.0,1.6,'es')", (vid,),
    )
    assert con.execute("SELECT language FROM words").fetchone()["language"] == "es"


def test_refuses_a_newer_archive(tmp_path):
    """Downgrading the archive would silently drop columns; refuse instead."""
    path = tmp_path / "future.db"
    c = sqlite3.connect(path)
    c.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    c.commit()
    c.close()
    with pytest.raises(RuntimeError, match="schema version"):
        connect(path)
