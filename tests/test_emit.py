"""S6 normalisation and S8 SRT serialisation. No network."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from pipeline.cue_layout import Sentence, format_srt, layout_track, profile_for
from pipeline.emit import write_srt
from pipeline.verify import normalise

ES = profile_for("es")
CMN = profile_for("cmn")


def _cues(texts, span=4.0):
    sentences = [
        Sentence(id=i, text=t, start=i * (span + 1), end=i * (span + 1) + span)
        for i, t in enumerate(texts)
    ]
    return layout_track(sentences, ES)[0]


# --------------------------------------------------------------------------- #
# S6 normalisation
# --------------------------------------------------------------------------- #


def test_case_insensitive():
    assert normalise("Comintern") == normalise("COMINTERN")


def test_diacritics_folded():
    """A rendering that differs only by an accent is not a terminology failure."""
    assert normalise("Sánchez") == normalise("Sanchez")
    assert normalise("Español") == normalise("espanol")


def test_arabic_diacritics_ignored():
    """Optional harakat never survive a round trip intact; comparing raw strings
    would report misses that are not misses."""
    assert normalise("الرِّفاق") == normalise("الرفاق")


def test_zero_width_joiners_ignored():
    assert normalise("س‍ا") == normalise("سا")


def test_distinct_words_stay_distinct():
    assert normalise("Komintern") != normalise("Kominform")


# --------------------------------------------------------------------------- #
# S8 SRT bytes
# --------------------------------------------------------------------------- #


def test_srt_written_with_crlf_and_no_bom(tmp_path):
    path = tmp_path / "es.srt"
    write_srt(path, _cues(["Hola comrades.", "Segunda linea."]))
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in data
    assert data.count(b"\n") == data.count(b"\r\n")   # no bare LF anywhere


def test_srt_is_valid_utf8(tmp_path):
    path = tmp_path / "cmn.srt"
    sentences = [Sentence(id=0, text="同志们，欢迎大家。", start=0.0, end=4.0)]
    write_srt(path, layout_track(sentences, CMN)[0])
    path.read_bytes().decode("utf-8")


def test_sha256_matches_the_bytes_on_disk(tmp_path):
    """I8 depends on this: the recorded digest must describe the actual file."""
    path = tmp_path / "es.srt"
    digest = write_srt(path, _cues(["Uno.", "Dos."]))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_emit_is_byte_reproducible(tmp_path):
    """Criterion 8 -- the one that proves the architecture. Same input, same
    bytes, so any rule can be retuned and the archive rebuilt without an API."""
    a, b = tmp_path / "a.srt", tmp_path / "b.srt"
    assert write_srt(a, _cues(["Uno.", "Dos."])) == write_srt(b, _cues(["Uno.", "Dos."]))
    assert a.read_bytes() == b.read_bytes()


def test_cue_numbering_is_sequential_from_one(tmp_path):
    path = tmp_path / "es.srt"
    write_srt(path, _cues(["Uno.", "Dos.", "Tres."]))
    numbers = [
        int(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().isdigit() and "-->" not in line
    ]
    assert numbers == list(range(1, len(numbers) + 1))


def test_timestamps_use_srt_comma_form(tmp_path):
    path = tmp_path / "es.srt"
    write_srt(path, _cues(["Uno."]))
    text = path.read_text(encoding="utf-8")
    assert "-->" in text
    stamp = text.split("-->")[0].strip().splitlines()[-1]
    assert stamp.count(":") == 2 and "," in stamp and "." not in stamp


def test_parent_directory_created(tmp_path):
    path = tmp_path / "deep" / "nested" / "es.srt"
    write_srt(path, _cues(["Uno."]))
    assert path.exists()


def test_no_cue_spans_two_sentences():
    """I6."""
    cues = _cues(["Primera frase aqui.", "Segunda frase aqui."])
    assert len({c.sentence_id for c in cues}) == 2
    for c in cues:
        assert isinstance(c.sentence_id, int)


def test_cues_never_overlap():
    """I7."""
    cues = _cues(["Uno dos tres.", "Cuatro cinco seis.", "Siete ocho nueve."])
    for a, b in zip(cues, cues[1:]):
        assert b.start >= a.end - 1e-9


def test_empty_track_produces_no_cues():
    assert layout_track([], ES)[0] == []


# --------------------------------------------------------------------------- #
# S6 regressions -- both of these were false readings of the ONLY automated
# quality signal across the seven languages nobody on the team reads.
# --------------------------------------------------------------------------- #


def test_arabic_survives_normalisation():
    """A strip range of 0x0610-0x0653 swallows the Arabic alphabet, not just its
    diacritics. Every rendering normalised to "" , "" is in everything, and
    Arabic scored a vacuous 100%."""
    for word in ("أليساندرو", "بريكس", "عالم من الديون"):
        assert normalise(word).strip(), f"{word!r} normalised away entirely"


def test_short_terms_need_word_boundaries():
    """`EC` matched inside "because", demanding an acronym's rendering in every
    sentence containing those two letters."""
    from pipeline.verify import contains_term
    assert not contains_term(normalise("because there is a lot"), normalise("EC"))
    assert contains_term(normalise("the EC met today"), normalise("EC"))


def test_boundaries_do_not_break_normal_terms():
    from pipeline.verify import contains_term
    assert contains_term(normalise("the Comintern met"), normalise("Comintern"))
    assert contains_term(normalise("Trotsky's position"), normalise("Trotsky"))
