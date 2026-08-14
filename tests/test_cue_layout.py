"""Invariant tests for cue_layout. No API keys, no network, no fixtures."""

from __future__ import annotations

import pytest

from pipeline.cue_layout import (
    Sentence,
    format_srt,
    format_timestamp,
    layout_sentence,
    layout_track,
    profile_for,
)

EN = profile_for("en")
DE = profile_for("de")
ZH = profile_for("zh")

LONG_EN = (
    "The tendency of the rate of profit to fall is not a prophecy of collapse, "
    "but a description of the contradiction at the heart of accumulation itself, "
    "and it remains the sharpest instrument we have for reading a crisis."
)


# --------------------------------------------------------------------------- #
# Profile resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "code,expect_width",
    [("zh-Hans", 16), ("zh_hant", 16), ("pt-BR", 42), ("es-419", 42), ("xx", 42)],
)
def test_profile_falls_back_on_primary_subtag(code, expect_width):
    assert profile_for(code).max_chars_per_line == expect_width


def test_profile_keeps_requested_code():
    assert profile_for("pt-BR").code == "pt-BR"


TARGETS = "es it fr pt de cmn hi id ru tr ar bn ur".split()


def test_every_configured_target_has_a_real_profile():
    """Invariant I9: no target may silently use the Latin fallback."""
    for code in TARGETS + ["en"]:
        assert profile_for(code).code == code, f"{code} fell back to defaults"


def test_cmn_is_not_treated_as_latin():
    cmn = profile_for("cmn")
    assert cmn.unspaced is True
    assert cmn.max_chars_per_line == 16
    assert cmn.max_cps < 12


def test_rtl_targets_are_flagged():
    assert profile_for("ar").rtl and profile_for("ur").rtl
    assert not profile_for("es").rtl


# --------------------------------------------------------------------------- #
# Width and line invariants -- these must never be violated silently
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("profile", [EN, DE, ZH])
def test_no_line_exceeds_width(profile):
    text = LONG_EN if profile is not ZH else "利润率下降的趋势并不是关于崩溃的预言，" * 4
    cues, violations = layout_track([Sentence(1, text, 0.0, 30.0)], profile)
    assert cues
    assert not [v for v in violations if v.kind == "line_overflow"]
    for cue in cues:
        assert len(cue.lines) <= profile.max_lines
        for line in cue.lines:
            assert len(line) <= profile.max_chars_per_line, line


def test_short_sentence_is_a_single_cue():
    cues, violations = layout_track([Sentence(1, "Comrades, welcome.", 0.0, 2.5)], EN)
    assert len(cues) == 1
    assert cues[0].lines == ("Comrades, welcome.",)
    assert not violations


def test_more_text_in_the_same_span_yields_at_least_as_many_cues():
    # Languages that expand (de/ru) legitimately produce different cue counts
    # from English for the same sentence. That divergence is correct, not a bug;
    # what must hold is monotonicity within a fixed span.
    span = (0.0, 20.0)
    short, _ = layout_track([Sentence(1, LONG_EN, *span)], EN)
    longer, _ = layout_track([Sentence(1, LONG_EN + " " + LONG_EN, *span)], EN)
    assert len(longer) > len(short)


def test_tracks_are_independent_across_languages():
    span = (0.0, 20.0)
    de_text = (
        "Der tendenzielle Fall der Profitrate ist keine Zusammenbruchsprophezeiung, "
        "sondern eine Beschreibung des Widerspruchs im Herzen der Akkumulation selbst, "
        "und sie bleibt das schärfste Instrument zur Deutung einer Krise, das wir haben."
    )
    for text, profile in ((LONG_EN, EN), (de_text, DE)):
        cues, _ = layout_track([Sentence(1, text, *span)], profile)
        assert cues[0].start == pytest.approx(span[0])
        assert cues[-1].end <= span[1] + 1e-6
        for cue in cues:
            assert all(len(l) <= profile.max_chars_per_line for l in cue.lines)


def test_break_prefers_punctuation():
    cues, _ = layout_track([Sentence(1, LONG_EN, 0.0, 20.0)], EN)
    joined = [c.text for c in cues]
    assert any(t.rstrip().endswith(",") for t in joined)


# --------------------------------------------------------------------------- #
# Timing invariants
# --------------------------------------------------------------------------- #


def test_cues_stay_inside_the_sentence_span():
    s = Sentence(1, LONG_EN, 12.4, 30.0)
    cues, _ = layout_sentence(s, EN)
    assert cues[0].start == pytest.approx(s.start)
    assert cues[-1].end <= s.end + 1e-6


def test_no_time_is_invented_or_lost():
    s = Sentence(1, LONG_EN, 0.0, 20.0)
    cues, _ = layout_sentence(s, EN)
    gaps = EN.min_gap * (len(cues) - 1)
    total = sum(c.duration for c in cues)
    assert total + gaps == pytest.approx(s.duration, abs=1e-6)


def test_cues_never_overlap_across_sentences():
    sentences = [
        Sentence(1, LONG_EN, 0.0, 12.0),
        Sentence(2, "And that is the point.", 12.0, 13.0),
        Sentence(3, LONG_EN, 13.0, 26.0),
    ]
    cues, _ = layout_track(sentences, EN)
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start


def test_indices_are_sequential_from_one():
    cues, _ = layout_track(
        [Sentence(1, LONG_EN, 0.0, 12.0), Sentence(2, LONG_EN, 13.0, 25.0)], EN
    )
    assert [c.index for c in cues] == list(range(1, len(cues) + 1))


def test_max_duration_forces_a_split():
    # Short text, very long span: one cue would hang on screen for 20 seconds.
    cues, _ = layout_track([Sentence(1, "The crisis is structural.", 0.0, 20.0)], EN)
    assert len(cues) >= 3
    assert all(c.duration <= EN.max_duration + 1e-6 for c in cues)


def test_short_cue_borrows_following_silence():
    sentences = [
        Sentence(1, "Yes.", 0.0, 0.3),
        Sentence(2, "Now, to the second point.", 8.0, 10.0),
    ]
    cues, _ = layout_track(sentences, EN)
    assert cues[0].duration >= EN.min_duration - 1e-6
    assert cues[0].end <= cues[1].start


# --------------------------------------------------------------------------- #
# Violations are reported, never silently swallowed
# --------------------------------------------------------------------------- #


def test_overlong_sentence_reports_cps_not_silence():
    # 30 seconds of speech crammed into a 4-second span.
    s = Sentence(1, LONG_EN * 2, 0.0, 4.0)
    cues, violations = layout_sentence(s, EN)
    assert cues, "must still emit something reviewable"
    assert any(v.kind == "cps" for v in violations)


def test_min_duration_violation_is_reported():
    s = Sentence(1, LONG_EN, 0.0, 1.2)
    _, violations = layout_sentence(s, EN)
    assert any(v.kind == "min_duration" for v in violations)


def test_unbreakable_token_reports_error_and_still_emits():
    s = Sentence(1, "See " + "x" * 120 + " now.", 0.0, 6.0)
    cues, violations = layout_sentence(s, EN)
    assert cues
    errors = [v for v in violations if v.kind == "line_overflow"]
    assert errors and errors[0].severity == "error"


def test_empty_text_is_an_error_not_a_crash():
    cues, violations = layout_sentence(Sentence(1, "   ", 0.0, 2.0), EN)
    assert cues == []
    assert violations[0].kind == "empty"


def test_colliding_spans_are_reported():
    sentences = [
        Sentence(1, "First point here.", 0.0, 5.0),
        Sentence(2, "Second point here.", 2.0, 7.0),  # ASR gave overlapping spans
    ]
    cues, violations = layout_track(sentences, EN)
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start
    assert any(v.kind == "overlap" for v in violations)


# --------------------------------------------------------------------------- #
# Unspaced scripts
# --------------------------------------------------------------------------- #


def test_chinese_does_not_start_a_line_with_a_particle():
    text = "利润率下降的趋势并不是关于崩溃的预言，而是对积累本身核心矛盾的描述。"
    cues, _ = layout_track([Sentence(1, text, 0.0, 12.0)], ZH)
    for cue in cues:
        for line in cue.lines:
            assert line[0] not in "的了着过吗呢吧，。"


def test_combining_marks_stay_attached():
    thai = profile_for("th")
    text = "การเปลี่ยนแปลงของอัตรากำไร" * 3
    cues, _ = layout_track([Sentence(1, text, 0.0, 12.0)], thai)
    import unicodedata

    for cue in cues:
        for line in cue.lines:
            assert not unicodedata.combining(line[0])


# --------------------------------------------------------------------------- #
# Determinism and serialisation
# --------------------------------------------------------------------------- #


def test_layout_is_deterministic():
    s = [Sentence(1, LONG_EN, 0.0, 14.0), Sentence(2, LONG_EN, 15.0, 30.0)]
    first = format_srt(layout_track(s, EN)[0])
    second = format_srt(layout_track(s, EN)[0])
    assert first == second


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0.0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (61.25, "00:01:01,250"),
        (3661.999, "01:01:01,999"),
        (-3.0, "00:00:00,000"),
    ],
)
def test_timestamp_format(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_srt_shape():
    cues, _ = layout_track([Sentence(1, LONG_EN, 0.0, 14.0)], EN)
    srt = format_srt(cues)
    assert srt.startswith("1\r\n")
    assert " --> " in srt
    assert srt.endswith("\r\n")
    assert "\ufeff" not in srt  # no BOM
    blocks = [b for b in srt.split("\r\n\r\n") if b.strip()]
    assert len(blocks) == len(cues)


# --------------------------------------------------------------------------- #
# Phrase segmentation (budoux) for unspaced scripts
# --------------------------------------------------------------------------- #

CMN = profile_for("cmn")


def _lines(text, profile=CMN, span=6.0):
    cues, _ = layout_track([Sentence(id=0, text=text, start=0.0, end=span)], profile)
    return [l for c in cues for l in c.lines]


def test_socialism_is_not_split_mid_word():
    """The M6 review case: 社会主义 came back as 社会主 / 义 -- the most central
    term in the archive, cut in half."""
    lines = _lines("以便我们在争取社会主义的斗争中武装自己。")
    assert len(lines) > 1
    joined = " / ".join(lines)
    assert "社会主 /" not in joined
    assert any("社会主义" in l for l in lines)


def test_personal_name_kept_whole():
    lines = _lines("现在，列夫·托洛茨基在1928年写了以下内容。")
    assert any("托洛茨基" in l for l in lines)


def test_digits_stay_together():
    """budoux segments 1928 as 19 / 28; the Latin-run rule must still win."""
    lines = _lines("现在，列夫·托洛茨基在1928年写了以下内容。")
    assert any("1928" in l for l in lines)


def test_no_line_exceeds_the_profile_width():
    for text in ("以便我们在争取社会主义的斗争中武装自己。",
                 "同时技术水平高，正如昨天若尔迪同志所说。",
                 "理解这一切对意识和阶级斗争的影响。"):
        for line in _lines(text):
            assert len(line) <= CMN.max_chars_per_line


def test_a_phrase_longer_than_the_line_still_wraps():
    """The penalty is finite on purpose: an unbroken run wider than the line has
    to break somewhere, and an ugly break beats no cue at all."""
    assert _lines("语" * 40)


def test_layout_stays_deterministic():
    """I5 -- budoux must not introduce run-to-run variation."""
    text = "以便我们在争取社会主义的斗争中武装自己。"
    assert _lines(text) == _lines(text)


def test_latin_layout_unaffected():
    en = profile_for("en")
    assert _lines("Comrades, welcome to the second day of the school.", en)
