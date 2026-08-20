"""Schema, migrations and connection helpers for the archive database.

One SQLite file holds every piece of state the pipeline owns. Stages never pass
data to each other directly -- they read and write here, which is what makes any
stage resumable and the whole archive rebuildable from scratch.

Schema version lives in ``PRAGMA user_version``. Migrations are forward-only and
applied in order at connect time.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "SCHEMA_VERSION",
    "connect",
    "effective_text",
    "migrate",
    "now",
]

SCHEMA_VERSION = 2

DEFAULT_PATH = Path("archive.db")


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

# Deviations from subtitle-pipeline-spec.md section 5, all settled in
# IMPLEMENTATION-PLAN.md section 4:
#
#   videos      + approved_at, leadoff_path   (the human gate; I2)
#   words       + language                    (bilingual pack tags each word)
#   sentences   + lang                        (Spanish is a language, not a flag)
#   sentences   + corrected_text (v2)         (attested ASR garbles; I12)
#   uploads     dropped                       (no publish stage)

_V1 = """
CREATE TABLE videos (
    id            INTEGER PRIMARY KEY,
    slug          TEXT UNIQUE NOT NULL,
    title         TEXT NOT NULL,
    source_path   TEXT NOT NULL,      -- the Finished Cut; must live under Finished/
    audio_path    TEXT NOT NULL,      -- extracted 16k mono FLAC
    audio_sha256  TEXT NOT NULL,      -- over the FLAC, never the source video (I1)
    duration_s    REAL NOT NULL,
    leadoff_path  TEXT,               -- speaker's notes, if any; glossary source
    youtube_id    TEXT,
    status        TEXT NOT NULL DEFAULT 'ingested',
    approved_at   TEXT,               -- set by `approve`; S5 refuses without it (I2)
    created_at    TEXT NOT NULL
);

CREATE TABLE asr_jobs (
    id              INTEGER PRIMARY KEY,
    video_id        INTEGER NOT NULL REFERENCES videos(id),
    provider_job_id TEXT,
    config_hash     TEXT NOT NULL,    -- hash of transcription_config
    audio_sha256    TEXT NOT NULL,    -- must match videos.audio_sha256
    status          TEXT NOT NULL,    -- submitted|running|done|failed
    raw_path        TEXT,             -- raw/asr/<slug>.json; write-once (I10)
    submitted_at    TEXT,
    completed_at    TEXT,
    error           TEXT
);

CREATE TABLE words (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos(id),
    idx        INTEGER NOT NULL,
    text       TEXT NOT NULL,
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    confidence REAL,
    speaker    TEXT,
    language   TEXT,                  -- from the bilingual pack: en|es
    is_punct   INTEGER NOT NULL DEFAULT 0,
    UNIQUE (video_id, idx)
);

CREATE TABLE sentences (
    id            INTEGER PRIMARY KEY,
    video_id      INTEGER NOT NULL REFERENCES videos(id),
    idx           INTEGER NOT NULL,
    asr_text      TEXT NOT NULL,      -- immutable, as transcribed
    edited_text   TEXT,               -- NULL until you edit; wins if set
    start_s       REAL NOT NULL,
    end_s         REAL NOT NULL,
    speaker       TEXT,
    lang          TEXT NOT NULL,      -- en|es; never mixed within a sentence
    mean_conf     REAL,
    flag          TEXT,               -- NULL|low_conf|non_speech
    excluded      INTEGER NOT NULL DEFAULT 0,
    reviewed_at   TEXT,
    UNIQUE (video_id, idx)
);

CREATE TABLE translations (
    id               INTEGER PRIMARY KEY,
    sentence_id      INTEGER NOT NULL REFERENCES sentences(id),
    lang             TEXT NOT NULL,
    text             TEXT NOT NULL,
    edited_text      TEXT,
    cache_key        TEXT NOT NULL,   -- see I4
    model            TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    glossary_version TEXT NOT NULL,
    status           TEXT NOT NULL,   -- ok|glossary_miss|failed
    created_at       TEXT NOT NULL,
    UNIQUE (sentence_id, lang)
);

CREATE TABLE translation_cache (
    cache_key  TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE glossary (
    id          INTEGER PRIMARY KEY,
    term_en     TEXT NOT NULL UNIQUE,
    priority    INTEGER NOT NULL DEFAULT 2,
    sounds_like TEXT,                 -- JSON array, for Speechmatics only
    notes       TEXT,
    source_slug TEXT,                 -- which leadoff contributed it
    verified_at TEXT,                 -- you signed it off; gate 1
    version     TEXT NOT NULL
);

CREATE TABLE glossary_renderings (
    glossary_id INTEGER NOT NULL REFERENCES glossary(id),
    lang        TEXT NOT NULL,
    rendering   TEXT NOT NULL,
    PRIMARY KEY (glossary_id, lang)
);

CREATE TABLE cue_runs (
    id             INTEGER PRIMARY KEY,
    video_id       INTEGER NOT NULL REFERENCES videos(id),
    lang           TEXT NOT NULL,
    layout_version TEXT NOT NULL,
    profile_json   TEXT NOT NULL,     -- the exact LangProfile used
    cue_count      INTEGER NOT NULL,
    srt_sha256     TEXT NOT NULL,
    path           TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    UNIQUE (video_id, lang)
);

CREATE TABLE violations (
    id          INTEGER PRIMARY KEY,
    cue_run_id  INTEGER NOT NULL REFERENCES cue_runs(id),
    sentence_id INTEGER REFERENCES sentences(id),
    kind        TEXT NOT NULL,        -- cps|min_duration|line_overflow|overlap|empty
    severity    TEXT NOT NULL,        -- warn|error
    detail      TEXT NOT NULL
);

CREATE INDEX idx_words_video     ON words (video_id, idx);
CREATE INDEX idx_sentences_video ON sentences (video_id, idx);
CREATE INDEX idx_trans_lang      ON translations (lang, status);
CREATE INDEX idx_violations_run  ON violations (cue_run_id, severity);
"""

# v2 adds the machine-correction layer. Three text columns, in precedence
# order edited > corrected > asr, each answering a different question:
# asr_text is what was heard and never changes; corrected_text is what the
# correction rules say it should have been, recomputed from scratch on every
# run so a rule can be withdrawn as easily as added; edited_text is what a
# human decided, and always wins.
_V2 = """
ALTER TABLE sentences ADD COLUMN corrected_text TEXT;
"""

MIGRATIONS: dict[int, str] = {1: _V1, 2: _V2}


# --------------------------------------------------------------------------- #
# Connection
# --------------------------------------------------------------------------- #


def now() -> str:
    """UTC timestamp in the one format the whole database uses."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str = DEFAULT_PATH, *, migrate_on_open: bool = True) -> sqlite3.Connection:
    """Open the archive, applying any outstanding migrations.

    WAL is verified working on the exFAT volume this archive lives on; readers
    do not block the writer, which matters once thirteen translation threads are
    running against one file.
    """
    con = sqlite3.connect(str(path), isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA synchronous=NORMAL")
    if migrate_on_open:
        migrate(con)
    return con


def effective_text(row) -> str:
    """The text every downstream stage must use.

    Precedence is edited > corrected > asr, and it lives here rather than being
    spelled out at each call site because getting it wrong is silent: the
    translation would simply be of the uncorrected sentence, and nothing would
    fail.
    """
    for key in ("edited_text", "corrected_text"):
        try:
            value = row[key]
        except (IndexError, KeyError):
            continue
        if value is not None:
            return value
    return row["asr_text"]


def migrate(con: sqlite3.Connection) -> int:
    """Apply forward migrations in order. Returns the resulting version."""
    version = con.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"archive is at schema version {version}, but this code only knows "
            f"{SCHEMA_VERSION}. Upgrade the code, do not downgrade the archive."
        )
    for target in range(version + 1, SCHEMA_VERSION + 1):
        con.executescript(MIGRATIONS[target])
        con.execute(f"PRAGMA user_version={target}")
    return SCHEMA_VERSION
