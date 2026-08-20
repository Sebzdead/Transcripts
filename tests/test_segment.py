"""S2 segmentation invariants. No network, no database."""

from __future__ import annotations

import pytest

from pipeline.segment import (
    MAX_WORD_S,
    build_sentences,
    parse_words,
    smooth_languages,
)


def _payload(items):
    results = []
    for it in items:
        kind = it.get("type", "word")
        alt = {"content": it["c"], "confidence": it.get("conf", 1.0)}
        if "spk" in it:
            alt["speaker"] = it["spk"]
        if "lang" in it:
            alt["language"] = it["lang"]
        entry = {"type": kind, "start_time": it["s"], "end_time": it["e"],
                 "alternatives": [alt]}
        if kind == "punctuation":
            entry["is_eos"] = it.get("eos", False)
            entry["attaches_to"] = "previous"
        results.append(entry)
    return {"results": results}


def _w(c, s, e, spk="S1", lang="en", conf=1.0):
    return {"c": c, "s": s, "e": e, "spk": spk, "lang": lang, "conf": conf}


def _p(c, s, eos=False, spk="S1", lang="en"):
    return {"type": "punctuation", "c": c, "s": s, "e": s, "eos": eos,
            "spk": spk, "lang": lang}


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def test_words_and_punctuation_both_parsed():
    words = parse_words(_payload([_w("Hello", 0, 0.4), _p(".", 0.4, eos=True)]))
    assert len(words) == 2
    assert words[0].is_punct is False
    assert words[1].is_punct is True and words[1].is_eos is True


def test_absurd_word_duration_is_clamped():
    """Melia stretches a word's end across the following silence -- the pilot
    has an "Okay" spanning 12.9s. Unclamped that becomes a cue parked on screen
    for thirteen seconds."""
    words = parse_words(_payload([_w("Okay", 0.24, 13.18)]))
    assert words[0].end_s == pytest.approx(0.24 + MAX_WORD_S)


def test_normal_durations_untouched():
    words = parse_words(_payload([_w("Okay", 0.24, 0.7)]))
    assert words[0].end_s == pytest.approx(0.7)


def test_unknown_result_types_ignored():
    payload = _payload([_w("Hello", 0, 0.4)])
    payload["results"].append({"type": "entity", "start_time": 1, "end_time": 2,
                               "alternatives": [{"content": "x"}]})
    assert len(parse_words(payload)) == 1


# --------------------------------------------------------------------------- #
# Language smoothing
# --------------------------------------------------------------------------- #


def test_isolated_word_absorbed_into_surrounding_language():
    """Diarization smears at turn boundaries; one Spanish word inside an English
    run is noise, and honouring it would produce a one-word sentence."""
    words = parse_words(_payload([
        _w("one", 0, 0.3), _w("two", 0.3, 0.6), _w("three", 0.6, 0.9),
        _w("cuatro", 0.9, 1.2, lang="es"),
        _w("five", 1.2, 1.5), _w("six", 1.5, 1.8), _w("seven", 1.8, 2.1),
    ]))
    smooth_languages(words)
    assert [w.language for w in words] == ["en"] * 7


def test_real_switch_is_preserved():
    items = [_w(f"en{i}", i * 0.3, i * 0.3 + 0.3) for i in range(4)]
    items += [_w(f"es{i}", 1.2 + i * 0.3, 1.5 + i * 0.3, lang="es") for i in range(4)]
    words = parse_words(_payload(items))
    smooth_languages(words)
    assert [w.language for w in words] == ["en"] * 4 + ["es"] * 4


def test_short_run_at_the_edge_is_not_erased():
    """A run at the start has nothing before it, so absorbing it would invent a
    label rather than repair one."""
    items = [_w("hola", 0, 0.3, lang="es")]
    items += [_w(f"en{i}", 0.3 + i * 0.3, 0.6 + i * 0.3) for i in range(5)]
    words = parse_words(_payload(items))
    smooth_languages(words)
    assert words[0].language == "es"


# --------------------------------------------------------------------------- #
# Boundaries
# --------------------------------------------------------------------------- #


def test_sentence_ends_at_eos_punctuation():
    words = parse_words(_payload([
        _w("Hello", 0, 0.4), _p(".", 0.4, eos=True),
        _w("World", 1.0, 1.4), _p(".", 1.4, eos=True),
    ]))
    out = build_sentences(words)
    assert [s.text for s in out] == ["Hello.", "World."]


def test_comma_does_not_end_a_sentence():
    words = parse_words(_payload([
        _w("Hello", 0, 0.4), _p(",", 0.4), _w("comrades", 0.5, 1.0),
        _p(".", 1.0, eos=True),
    ]))
    assert [s.text for s in build_sentences(words)] == ["Hello, comrades."]


def test_speaker_change_always_forces_a_boundary():
    words = parse_words(_payload([
        _w("Hello", 0, 0.4), _w("there", 0.4, 0.8),
        _w("Reply", 1.0, 1.4, spk="S2"), _p(".", 1.4, eos=True, spk="S2"),
    ]))
    out = build_sentences(words)
    assert len(out) == 2
    assert out[0].speaker == "S1" and out[1].speaker == "S2"


def test_language_change_forces_a_boundary():
    words = parse_words(_payload([
        _w("Hello", 0, 0.4), _w("there", 0.4, 0.8),
        _w("Hola", 1.0, 1.4, lang="es"), _w("amigos", 1.4, 1.8, lang="es"),
        _p(".", 1.8, eos=True, lang="es"),
    ]))
    out = build_sentences(words)
    assert len(out) == 2
    assert out[0].lang == "en" and out[1].lang == "es"


def test_no_sentence_mixes_languages():
    words = parse_words(_payload([
        _w("Hello", 0, 0.4), _w("there", 0.4, 0.8), _w("friend", 0.8, 1.2),
        _w("Hola", 1.4, 1.8, lang="es"), _w("amigos", 1.8, 2.2, lang="es"),
        _w("buenos", 2.2, 2.6, lang="es"),
    ]))
    smooth_languages(words)
    for s in build_sentences(words):
        assert s.lang in ("en", "es")
    assert {s.lang for s in build_sentences(words)} == {"en", "es"}


# --------------------------------------------------------------------------- #
# Spans
# --------------------------------------------------------------------------- #


def test_long_span_is_split_at_the_longest_pause():
    items = [_w(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(20)]
    items[12] = _w("w12", 14.0, 14.4)  # a 4.1s gap before this word
    for i in range(13, 20):
        items[i] = _w(f"w{i}", 14.0 + (i - 12) * 0.5, 14.4 + (i - 12) * 0.5)
    words = parse_words(_payload(items))
    out = build_sentences(words, max_span_s=10.0)
    assert len(out) > 1
    assert all(s.end_s - s.start_s <= 10.0 + 1e-6 for s in out)


def test_short_sentence_merged_forward():
    words = parse_words(_payload([
        _w("Yes", 0, 0.1), _p(".", 0.1, eos=True),
        _w("Now", 0.4, 1.2), _w("listen", 1.2, 2.0), _p(".", 2.0, eos=True),
    ]))
    out = build_sentences(words, min_span_s=0.3)
    assert len(out) == 1
    assert out[0].text.startswith("Yes.")


def test_short_sentence_not_merged_across_a_speaker_change():
    words = parse_words(_payload([
        _w("Yes", 0, 0.1), _p(".", 0.1, eos=True),
        _w("Now", 0.4, 1.2, spk="S2"), _p(".", 1.2, eos=True, spk="S2"),
    ]))
    out = build_sentences(words, min_span_s=0.3)
    assert len(out) == 2


def test_spans_are_not_padded():
    """S2 owns no timing adjustment; cue layout does. Padding here makes cues
    drift out of sync with speech for reasons invisible three stages later."""
    words = parse_words(_payload([
        _w("Hello", 1.25, 1.9), _w("there", 2.0, 2.6), _p(".", 2.6, eos=True),
    ]))
    s = build_sentences(words)[0]
    assert s.start_s == pytest.approx(1.25)
    assert s.end_s == pytest.approx(2.6)


def test_sentences_are_ordered_and_non_overlapping():
    """I3, asserted rather than trusted."""
    items = []
    for i in range(30):
        items.append(_w(f"w{i}", i * 0.6, i * 0.6 + 0.5, spk=f"S{i % 3}"))
    out = build_sentences(parse_words(_payload(items)))
    for a, b in zip(out, out[1:]):
        assert b.start_s >= a.end_s - 1e-6
    assert [s.idx for s in out] == list(range(len(out)))


def test_mean_confidence_ignores_punctuation():
    words = parse_words(_payload([
        _w("a", 0, 0.5, conf=0.4), _w("b", 0.5, 1.0, conf=0.6),
        _p(".", 1.0, eos=True),
    ]))
    assert build_sentences(words)[0].mean_conf == pytest.approx(0.5)


def test_empty_input_yields_nothing():
    assert build_sentences(parse_words({"results": []})) == []


# --------------------------------------------------------------------------- #
# The database path
# --------------------------------------------------------------------------- #


def _segment_env(tmp_path):
    """A video with one done ASR job whose raw JSON is on disk."""
    import json
    from dataclasses import dataclass
    from pathlib import Path

    from pipeline import db
    from pipeline.asr import config_hash, current_config
    from pipeline.ingest import Talk

    @dataclass(frozen=True)
    class _S:
        asr_model: str = "melia-1"
        asr_language: str = "multi"
        asr_domain: str = ""
        asr_operating_point: str = "enhanced"
        asr_diarization: str = "speaker"
        max_span_s: float = 20.0
        min_span_s: float = 0.3

    con = db.connect(tmp_path / "a.db")
    con.execute(
        "INSERT INTO videos (id, slug, title, source_path, audio_path, audio_sha256,"
        " duration_s, created_at, approved_at, status)"
        " VALUES (1,'t','T','s','a','h',10,'now','2026-08-13T00:00:00Z','approved')"
    )
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(_payload([
        _w("Comrades", 0.0, 0.5), _p(".", 0.5, eos=True),
        _w("Welcome", 1.0, 1.5), _p(".", 1.5, eos=True),
    ])), encoding="utf-8")
    settings = _S()
    con.execute(
        "INSERT INTO asr_jobs (video_id, provider_job_id, config_hash, audio_sha256,"
        " status, submitted_at, completed_at, raw_path)"
        " VALUES (1,'j',?, 'h', 'done', 'now', 'now', ?)",
        (config_hash(current_config(settings, con)), str(raw)),
    )
    talk = Talk(slug="t", title="T", source=Path("x"), leadoff=None)
    return con, talk, settings


def test_segment_writes_sentences(tmp_path):
    from pipeline.segment import segment

    con, talk, settings = _segment_env(tmp_path)
    n = segment(con, talk, settings, low_conf=0.55, force=True)
    assert n == 2
    con.close()


def test_resegmenting_revokes_approval(tmp_path):
    """I2 means a human read *this* transcript. Re-segmenting replaces every
    sentence, so an approval carried over from the previous cut would let S5
    spend on text nobody has seen."""
    from pipeline.segment import segment

    con, talk, settings = _segment_env(tmp_path)
    assert con.execute("SELECT approved_at FROM videos").fetchone()[0] is not None
    segment(con, talk, settings, low_conf=0.55, force=True)
    row = con.execute("SELECT approved_at, status FROM videos").fetchone()
    assert row["approved_at"] is None
    assert row["status"] == "segmented"
    con.close()
