"""Language matrix invariants. No API keys, no network."""

from __future__ import annotations

import pytest

from pipeline.config import (
    ALL_LANGS,
    SOURCE,
    TARGETS,
    Language,
    assert_codes_unique,
    assert_profiles_resolve,
    lang_by_internal,
    load_settings,
)
from pipeline.cue_layout import PROFILES, profile_for


def test_thirteen_targets_plus_source():
    assert len(TARGETS) == 13
    assert len(ALL_LANGS) == 14
    assert SOURCE.internal == "en"


def test_i9_every_target_resolves_exactly():
    """No configured language may reach its profile by fallback."""
    assert_profiles_resolve()


def test_codes_are_unique():
    assert_codes_unique()


def test_cmn_does_not_fall_back_to_latin():
    """The specific trap from spec section 3.2.

    `cmn` resolving by primary subtag would find nothing and silently return the
    42-character Latin profile -- shipping unreadable Chinese subtitles with no
    error anywhere. This is the single most expensive silent failure the layout
    stage can produce, so it gets its own test rather than relying on I9 alone.
    """
    profile = profile_for("cmn")
    assert profile.code == "cmn"
    assert profile.max_chars_per_line == 16
    assert profile.unspaced is True
    assert profile.max_chars_per_line != PROFILES["en"].max_chars_per_line


def test_three_code_systems_actually_disagree():
    """Mandarin is the case where all three codes differ; guard it explicitly."""
    cmn = lang_by_internal("cmn")
    assert cmn.internal == "cmn"
    assert cmn.yt_tag == "zh-Hans"
    assert cmn.prompt_name == "Simplified Chinese"
    assert len({cmn.internal, cmn.yt_tag, cmn.prompt_name}) == 3


def test_regional_variants_are_named_not_coded():
    """The model needs the variant spelled out or it drifts mid-talk."""
    pt = lang_by_internal("pt")
    assert pt.yt_tag == "pt-BR"
    assert "Brazilian" in pt.prompt_name

    es = lang_by_internal("es")
    assert es.yt_tag == "es"
    assert "neutral" in es.prompt_name.lower()


def test_rtl_languages_have_rtl_profiles():
    for code in ("ar", "ur"):
        assert profile_for(lang_by_internal(code).layout_code).rtl is True


def test_every_language_has_a_register_note():
    """The register note is the highest-leverage line in the prompt; an empty
    one means a whole language ships with unspecified formality."""
    for lang in ALL_LANGS:
        assert lang.register.strip(), f"{lang.internal} has no register note"


def test_german_register_is_informal():
    """A political address to comrades takes `ihr`; `Sie` reads as addressing
    strangers and would be wrong for every cue in the track."""
    de = lang_by_internal("de")
    assert "ihr" in de.register
    assert "NEVER the formal 'Sie'" in de.register


def test_unknown_language_raises():
    with pytest.raises(KeyError):
        lang_by_internal("xx")


def test_i9_catches_a_bad_profile(monkeypatch):
    """The assertion must actually fail on a fallback, not just pass today."""
    import pipeline.config as cfg

    bogus = Language("qq", "Nonsense", "qq", "qq", "Qq", "none")
    monkeypatch.setattr(cfg, "ALL_LANGS", (bogus,))
    with pytest.raises(AssertionError, match="I9 violated"):
        cfg.assert_profiles_resolve()


def test_settings_load_from_toml():
    s = load_settings("config.toml")
    assert s.translate_context_sentences == 5
    assert s.translate_batch_size > 1
    assert s.asr_operating_point == "enhanced"


def test_asr_config_is_not_auto():
    """`language = "auto"` picks one predominant language for the whole file,
    which re-disguises Spanish as English and rejects genuinely mixed files."""
    s = load_settings("config.toml")
    assert s.asr_language != "auto"


def test_asr_uses_the_model_settled_at_m2():
    """Measured on the pilot: only melia-1 labels language per word, which is
    the sole thing that can separate a consecutively-interpreted Spanish
    contribution from its English rendering."""
    s = load_settings("config.toml")
    assert s.asr_model == "melia-1"
    assert s.asr_language == "multi"
