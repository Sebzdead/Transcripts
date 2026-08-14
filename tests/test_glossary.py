"""Glossary versioning, vocab validation and chunking. No network."""

from __future__ import annotations

import json

import pytest

from pipeline import db
from pipeline.config import TARGETS
from pipeline.glossary import (
    ROW_ID,
    additional_vocab,
    chunk_document,
    current_version,
    normalise_sounds_like,
    read_tsv,
    write_tsv,
)


@pytest.fixture()
def con(tmp_path):
    c = db.connect(tmp_path / "g.db")
    yield c
    c.close()


def _term(con, term, *, sounds=None, verified=True, priority=1):
    cur = con.execute(
        "INSERT INTO glossary (term_en, priority, sounds_like, notes, source_slug,"
        " verified_at, version) VALUES (?,?,?,?,?,?,?)",
        (term, priority, json.dumps(sounds) if sounds else None, "[person]",
         "pilot", db.now() if verified else None, "v"),
    )
    return cur.lastrowid


def _rendering(con, gid, lang, text):
    con.execute(
        "INSERT INTO glossary_renderings (glossary_id, lang, rendering) VALUES (?,?,?)",
        (gid, lang, text),
    )


# --------------------------------------------------------------------------- #
# Version
# --------------------------------------------------------------------------- #


def test_empty_glossary_has_a_version(con):
    assert current_version(con) == "g-empty"


def test_version_is_stable_across_calls(con):
    _term(con, "Comintern")
    assert current_version(con) == current_version(con)


def test_version_changes_when_a_term_is_added(con):
    _term(con, "Comintern")
    before = current_version(con)
    _term(con, "Trotskyist")
    assert current_version(con) != before


def test_version_changes_when_a_rendering_changes(con):
    gid = _term(con, "Comintern")
    _rendering(con, gid, "de", "Komintern")
    before = current_version(con)
    con.execute("UPDATE glossary_renderings SET rendering='Kominterne' WHERE glossary_id=?", (gid,))
    assert current_version(con) != before


def test_unverified_terms_do_not_move_the_version(con):
    """Generating renderings must not invalidate every cached translation before
    you have signed them off (I4)."""
    _term(con, "Comintern")
    before = current_version(con)
    _term(con, "Draft Term", verified=False)
    assert current_version(con) == before


# --------------------------------------------------------------------------- #
# additional_vocab
# --------------------------------------------------------------------------- #


def test_vocab_includes_verified_terms_only(con):
    _term(con, "Comintern")
    _term(con, "Unsigned", verified=False)
    contents = [e["content"] for e in additional_vocab(con)]
    assert contents == ["Comintern"]


def test_vocab_carries_sounds_like(con):
    _term(con, "Comintern", sounds=["kom in tern"])
    entry = additional_vocab(con)[0]
    assert entry["sounds_like"] == ["kom in tern"]


def test_vocab_omits_sounds_like_when_absent(con):
    _term(con, "Trotsky")
    assert "sounds_like" not in additional_vocab(con)[0]


def test_overlong_terms_are_excluded_and_reported(con, capsys):
    """Speechmatics drops entries over six words silently. Silence is the
    problem -- a glossary term that never reached ASR looks like a term the
    speaker never said. So leave it out here and say so, but keep it in the
    glossary: the cap belongs to ASR vocab, and the term still fixes translation.
    """
    _term(con, "one two three four five six seven")
    _term(con, "Comintern")
    assert [e["content"] for e in additional_vocab(con)] == ["Comintern"]
    assert "one two three four five six seven" in capsys.readouterr().err


def test_six_words_is_allowed(con):
    _term(con, "one two three four five six")
    assert len(additional_vocab(con)) == 1


def test_overlong_sounds_like_dropped_without_killing_the_term(con):
    _term(con, "Comintern", sounds=["kom in tern", "a b c d e f g"])
    assert additional_vocab(con)[0]["sounds_like"] == ["kom in tern"]


def test_priority_one_terms_come_first(con):
    _term(con, "Concept", priority=2)
    _term(con, "Trotsky", priority=1)
    assert [e["content"] for e in additional_vocab(con)] == ["Trotsky", "Concept"]


# --------------------------------------------------------------------------- #
# sounds_like format
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("TROT-skee", "trotskee"),              # stress capitals carry no meaning
        ("ah-leh-SAHN-dro", "ahlehsahndro"),    # hyphens are syllable breaks
        ("lee-on trot-skee", "leeon trotskee"),  # spaces separate words, keep them
        ("nyohki", "nyohki"),                   # already correct, untouched
        ("  bohnuh  pahrtizum ", "bohnuh pahrtizum"),
        ("", ""),
    ],
)
def test_sounds_like_normalised_to_plain_spelling(raw, expected):
    """Speechmatics wants plain phonetic spelling ("nyohki"), not dictionary
    notation. A hyphenated value is not an error anywhere -- it just quietly
    fails to help, which is the worst kind of wrong for this field."""
    assert normalise_sounds_like(raw) == expected


@pytest.mark.parametrize("raw", ["C.E.O.", "c.p.u.s.a."])
def test_acronym_period_form_is_preserved(raw):
    """The period form appears verbatim in the Speechmatics docs."""
    assert normalise_sounds_like(raw) == raw.upper()


def test_normalisation_applied_on_read_back(con, tmp_path):
    gid = _term(con, "Trotsky", sounds=["trotskee"])
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    out.write_text(out.read_text(encoding="utf-8").replace("trotskee", "TROT-skee"),
                   encoding="utf-8")
    read_tsv(con, out)
    stored = json.loads(
        con.execute("SELECT sounds_like FROM glossary WHERE id=?", (gid,)).fetchone()[0]
    )
    assert stored == ["trotskee"]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


def test_chunking_splits_on_paragraphs(con):
    text = "\n\n".join(" ".join(["word"] * 500) for _ in range(5))
    chunks = chunk_document(text, target_words=1200)
    assert len(chunks) > 1
    assert all("word" in c for c in chunks)


def test_chunking_never_splits_a_paragraph(con):
    text = "\n\n".join(f"para{i} " + " ".join(["w"] * 400) for i in range(4))
    for chunk in chunk_document(text, target_words=500):
        for para in chunk.split("\n\n"):
            assert para.startswith("para")


def test_short_document_is_one_chunk(con):
    assert len(chunk_document("a short leadoff", target_words=1200)) == 1


def test_every_word_survives_chunking(con):
    text = "\n\n".join(f"paragraph {i} content here" for i in range(20))
    joined = " ".join(chunk_document(text, target_words=10))
    for i in range(20):
        assert f"paragraph {i}" in joined


# --------------------------------------------------------------------------- #
# TSV
# --------------------------------------------------------------------------- #


def test_tsv_shows_six_languages_by_default(con, tmp_path):
    gid = _term(con, "Comintern")
    _rendering(con, gid, "de", "Komintern")
    _rendering(con, gid, "cmn", "共产国际")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    header = out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert "de" in header and "cmn" not in header


def test_tsv_all_langs_shows_thirteen(con, tmp_path):
    _term(con, "Comintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out, all_langs=True)
    header = out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert "cmn" in header and "ur" in header


def test_tsv_rows_have_no_stray_tabs(con, tmp_path):
    gid = _term(con, "Comintern", sounds=["kom in tern", "commie tern"])
    _rendering(con, gid, "de", "Komintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len({len(line.split("\t")) for line in lines}) == 1


# --------------------------------------------------------------------------- #
# Read-back: what makes Gate 1 a gate rather than a ceremony
# --------------------------------------------------------------------------- #


def test_your_rendering_edit_is_applied(con, tmp_path):
    gid = _term(con, "Comintern")
    _rendering(con, gid, "de", "Wrong")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    out.write_text(out.read_text(encoding="utf-8").replace("Wrong", "Komintern"), encoding="utf-8")

    changed_r, _, _, _ = read_tsv(con, out)
    assert changed_r == 1
    row = con.execute(
        "SELECT rendering FROM glossary_renderings WHERE glossary_id=? AND lang='de'", (gid,)
    ).fetchone()
    assert row["rendering"] == "Komintern"


def test_deleting_a_row_strikes_the_term(con, tmp_path):
    _term(con, "Comintern")
    _term(con, "Spurious Term")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    kept = [l for l in out.read_text(encoding="utf-8").splitlines()
            if "Spurious Term" not in l]
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")

    _, _, dropped, _ = read_tsv(con, out)
    assert dropped == ["Spurious Term"]
    assert con.execute("SELECT count(*) FROM glossary").fetchone()[0] == 1


def test_sounds_like_edit_is_applied(con, tmp_path):
    gid = _term(con, "Comintern", sounds=["wrong"])
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    out.write_text(out.read_text(encoding="utf-8").replace("wrong", "kom in tern, commie tern"),
                   encoding="utf-8")
    _, changed_s, _, _ = read_tsv(con, out)
    assert changed_s == 1
    stored = json.loads(
        con.execute("SELECT sounds_like FROM glossary WHERE id=?", (gid,)).fetchone()[0]
    )
    assert stored == ["kom in tern", "commie tern"]


def test_round_trip_with_no_edits_changes_nothing(con, tmp_path):
    gid = _term(con, "Comintern")
    _rendering(con, gid, "de", "Komintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    before = current_version(con)
    assert read_tsv(con, out) == (0, 0, [], [])
    assert current_version(con) == before


def test_spreadsheet_stripped_trailing_tabs_survive(con, tmp_path):
    """Excel and git both eat trailing empty columns. Padding rather than
    rejecting means a round trip through a spreadsheet is survivable."""
    _term(con, "Comintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    mangled = [line.rstrip("\t") for line in out.read_text(encoding="utf-8").splitlines()]
    out.write_text("\n".join(mangled) + "\n", encoding="utf-8")
    changed_r, changed_s, dropped, renamed = read_tsv(con, out)
    assert (changed_r, changed_s, dropped, renamed) == (0, 0, [], [])


def test_row_id_column_is_not_read_as_indonesian(con, tmp_path):
    """`id` is Indonesian's ISO code. A row-identifier column named `id` is
    indistinguishable from a rendering column, and the read-back wrote each
    term's numeric row id in as its Indonesian translation -- in one of the
    seven languages nobody on the team reads, so it would have shipped."""
    gid = _term(con, "Comintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out, all_langs=True)
    header = out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    # `id` may appear exactly once, as Indonesian's rendering column -- never as
    # the identifier.
    assert header[0] == ROW_ID
    assert header.count("id") == 1
    assert header.index("id") != 0

    read_tsv(con, out)
    row = con.execute(
        "SELECT rendering FROM glossary_renderings WHERE glossary_id=? AND lang='id'",
        (gid,),
    ).fetchone()
    assert row is None or not row["rendering"].isdigit()


def test_no_bookkeeping_column_collides_with_a_language_code(con, tmp_path):
    """Guards the whole class, not just `id`. Any future column named after a
    language code would be silently read as a rendering."""
    codes = {t.internal for t in TARGETS}
    _term(con, "Comintern")
    out = tmp_path / "g.tsv"
    write_tsv(con, out, all_langs=True)
    header = out.read_text(encoding="utf-8").splitlines()[0].split("\t")
    bookkeeping = [h for h in header if h not in codes]
    assert set(bookkeeping) == {ROW_ID, "term_en", "priority", "kind",
                                "sounds_like", "source", "verified"}
    assert len(header) == len(bookkeeping) + len(codes)


def test_renaming_a_term_is_not_read_as_delete_plus_invent(con, tmp_path):
    """Correcting a misheard name must keep the row -- and its renderings."""
    gid = _term(con, "Alessandro")
    _rendering(con, gid, "de", "Alessandro")
    out = tmp_path / "g.tsv"
    write_tsv(con, out)
    out.write_text(out.read_text(encoding="utf-8").replace("Alessandro\t", "Alejandro\t", 1),
                   encoding="utf-8")
    _, _, dropped, renamed = read_tsv(con, out)
    assert dropped == []
    assert renamed == [("Alessandro", "Alejandro")]
    assert con.execute("SELECT term_en FROM glossary WHERE id=?", (gid,)).fetchone()[0] == "Alejandro"


def test_missing_required_column_fails_loudly(con, tmp_path):
    out = tmp_path / "g.tsv"
    out.write_text("wrong\theader\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        read_tsv(con, out)
