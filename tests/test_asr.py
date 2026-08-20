"""S1 config construction and job identity. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.asr import build_config, config_hash, raw_path_for


class _Settings:
    asr_language = "en"
    asr_domain = None
    asr_operating_point = "enhanced"
    asr_model = None


@pytest.fixture()
def settings():
    return _Settings()


VOCAB = [{"content": "Comintern", "sounds_like": ["kominturn"]}]


# --------------------------------------------------------------------------- #
# Enhanced
# --------------------------------------------------------------------------- #


def test_enhanced_config_shape(settings):
    tc = build_config(settings, VOCAB)["transcription_config"]
    assert tc["language"] == "en"
    assert tc["operating_point"] == "enhanced"
    assert tc["diarization"] == "speaker"
    assert tc["additional_vocab"] == VOCAB
    assert "punctuation_overrides" in tc


def test_empty_vocab_omits_the_key(settings):
    """Sending an empty list is not the same as sending nothing, and it would
    change the config hash for no reason."""
    assert "additional_vocab" not in build_config(settings, [])["transcription_config"]


def test_domain_only_present_when_set(settings):
    assert "domain" not in build_config(settings, [])["transcription_config"]
    tc = build_config(settings, [], language="es", domain="bilingual-en")["transcription_config"]
    assert tc["domain"] == "bilingual-en"


def test_overrides_beat_settings(settings):
    tc = build_config(settings, [], language="es")["transcription_config"]
    assert tc["language"] == "es"


# --------------------------------------------------------------------------- #
# Melia
# --------------------------------------------------------------------------- #


def test_melia_config_shape(settings):
    tc = build_config(settings, [], model="melia-1")["transcription_config"]
    assert tc["model"] == "melia-1"
    assert tc["language"] == "multi"
    assert tc["language_hints"] == ["en", "es"]
    assert tc["diarization"] == "speaker"


def test_melia_omits_what_it_rejects(settings):
    """The service returns HTTP 400 for either of these, so they must never be
    sent rather than be discovered at submission."""
    tc = build_config(settings, [], model="melia-1")["transcription_config"]
    assert "additional_vocab" not in tc
    assert "punctuation_overrides" not in tc
    assert "operating_point" not in tc


def test_melia_with_a_glossary_refuses_and_explains(settings):
    """Choosing Melia means the glossary never reaches ASR. Silently dropping it
    would waste Gate 1 without anyone noticing."""
    with pytest.raises(SystemExit, match="does not accept additional_vocab"):
        build_config(settings, VOCAB, model="melia-1")


def test_melia_never_sends_auto(settings):
    """melia-1 errors on language 'auto'; it must be 'multi'."""
    tc = build_config(settings, [], model="melia-1")["transcription_config"]
    assert tc["language"] != "auto"


# --------------------------------------------------------------------------- #
# Job identity (I10)
# --------------------------------------------------------------------------- #


def test_hash_is_stable(settings):
    a = build_config(settings, VOCAB)
    b = build_config(settings, VOCAB)
    assert config_hash(a) == config_hash(b)


def test_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_hash_changes_with_language(settings):
    assert config_hash(build_config(settings, [])) != config_hash(
        build_config(settings, [], language="es")
    )


def test_hash_changes_with_vocab(settings):
    assert config_hash(build_config(settings, [])) != config_hash(
        build_config(settings, VOCAB)
    )


def test_hash_changes_with_model(settings):
    assert config_hash(build_config(settings, [])) != config_hash(
        build_config(settings, [], model="melia-1")
    )


AUDIO_A = "a" * 64
AUDIO_B = "b" * 64


def test_different_configs_write_different_files(settings):
    """I10: re-transcription writes a new file, it never overwrites."""
    raw = Path("raw")
    a = raw_path_for(raw, "pilot", config_hash(build_config(settings, [])), AUDIO_A)
    b = raw_path_for(
        raw, "pilot", config_hash(build_config(settings, [], model="melia-1")), AUDIO_A
    )
    assert a != b
    assert a.parent == b.parent == raw / "asr"
    assert a.name.startswith("pilot.") and a.suffix == ".json"


def test_recut_audio_writes_a_different_file(settings):
    """Same config, new cut. Keyed on the config alone these collided, and I10
    refused the write after the job had already run -- losing a paid result that
    Speechmatics will not serve again."""
    raw = Path("raw")
    digest = config_hash(build_config(settings, []))
    assert raw_path_for(raw, "pilot", digest, AUDIO_A) != raw_path_for(
        raw, "pilot", digest, AUDIO_B
    )


def test_same_config_and_audio_is_the_same_file(settings):
    raw = Path("raw")
    digest = config_hash(build_config(settings, []))
    assert raw_path_for(raw, "pilot", digest, AUDIO_A) == raw_path_for(
        raw, "pilot", digest, AUDIO_A
    )
