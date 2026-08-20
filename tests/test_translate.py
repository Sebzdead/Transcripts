"""S5 cache keys, prompt assembly and response validation. No network.

The id-drift tests are the important ones: positional matching is the most
common failure in batch LLM translation, and it corrupts the timeline silently.
"""

from __future__ import annotations

import pytest

from pipeline.config import lang_by_internal
from pipeline.deepseek import DeepSeekError, _decode_json
from pipeline.translate import (
    NON_LATIN,
    build_messages,
    _looks_echoed,
    cache_key,
    validate_response,
)

ES = lang_by_internal("es")
RU = lang_by_internal("ru")


def _s(idx, text, start=0.0, end=4.0):
    return {"idx": idx, "text": text, "start_s": start, "end_s": end}


# --------------------------------------------------------------------------- #
# Cache key (I4)
# --------------------------------------------------------------------------- #


def test_key_is_stable():
    a = cache_key("Hello", "es", "g1", "p1", "m1")
    assert a == cache_key("Hello", "es", "g1", "p1", "m1")


@pytest.mark.parametrize("changed", [
    ("Hello!", "es", "g1", "p1", "m1"),   # source text
    ("Hello", "de", "g1", "p1", "m1"),    # language
    ("Hello", "es", "g2", "p1", "m1"),    # glossary version
    ("Hello", "es", "g1", "p2", "m1"),    # prompt version
    ("Hello", "es", "g1", "p1", "m2"),    # model
])
def test_every_component_invalidates(changed):
    assert cache_key("Hello", "es", "g1", "p1", "m1") != cache_key(*changed)


def test_thinking_mode_is_part_of_model_identity():
    """Reasoning changes the output materially, so a translation produced with
    it on must not be reused when it is off."""
    on = cache_key("Hello", "es", "g1", "p1", "deepseek-v4-flash:high")
    off = cache_key("Hello", "es", "g1", "p1", "deepseek-v4-flash:disabled")
    assert on != off


def test_one_edited_sentence_invalidates_only_its_own_translations():
    before = {l: cache_key("Hello", l, "g1", "p1", "m") for l in ("es", "de", "fr")}
    after = {l: cache_key("Hello there", l, "g1", "p1", "m") for l in ("es", "de", "fr")}
    assert set(before.values()).isdisjoint(after.values())


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


def test_system_is_stable_across_batches():
    """It must be byte-identical for a whole language run or DeepSeek's prefix
    cache never engages, and input is ~50x cheaper on a hit."""
    a, _ = build_messages(ES, [_s(0, "one")], [], {})
    b, _ = build_messages(ES, [_s(9, "different")], [_s(8, "ctx")], {"Comintern": "Comintern"})
    assert a == b


def test_register_reaches_the_prompt():
    system, _ = build_messages(lang_by_internal("de"), [_s(0, "x")], [], {})
    assert "ihr" in system and "Sie" in system


def test_glossary_block_only_carries_terms_in_this_batch():
    terms = {"Comintern": "Komintern", "Bonapartism": "Bonapartismus"}
    _, user = build_messages(ES, [_s(0, "The Comintern met")], [], terms)
    assert "Komintern" in user
    assert "Bonapartismus" not in user


def test_glossary_matching_is_case_insensitive():
    _, user = build_messages(ES, [_s(0, "the comintern met")], [], {"Comintern": "Komintern"})
    assert "Komintern" in user


def test_context_is_marked_as_not_for_translation():
    _, user = build_messages(ES, [_s(1, "target")], [_s(0, "earlier")], {})
    assert "do not translate" in user.lower()
    assert "earlier" in user


def test_no_context_block_when_there_is_none():
    _, user = build_messages(ES, [_s(0, "target")], [], {})
    assert "CONTEXT" not in user


def test_length_pressure_only_on_tight_sentences():
    tight = _s(0, "x" * 200, 0.0, 2.0)      # 100 cps
    roomy = _s(1, "short", 0.0, 10.0)
    _, user = build_messages(ES, [tight, roomy], [], {})
    assert "must fit" in user.split("1:")[0]
    assert "must fit" not in user.split("1:")[1]


def test_every_id_appears_in_the_prompt():
    batch = [_s(i, f"sentence {i}") for i in (7, 8, 9)]
    _, user = build_messages(ES, batch, [], {})
    for i in (7, 8, 9):
        assert f"{i}: sentence {i}" in user


# --------------------------------------------------------------------------- #
# Response validation -- id drift
# --------------------------------------------------------------------------- #


def test_clean_response_accepted():
    batch = [_s(0, "a"), _s(1, "b")]
    got, missing, problems = validate_response(
        {"translations": {"0": "A", "1": "B"}}, batch, ES)
    assert got == {0: "A", 1: "B"} and not missing and not problems


def test_missing_id_is_reported_not_guessed():
    """The failure mode this whole design exists to prevent: a dropped segment
    must never shift the rest onto the wrong timestamps."""
    batch = [_s(0, "a"), _s(1, "b"), _s(2, "c")]
    got, missing, _ = validate_response(
        {"translations": {"0": "A", "2": "C"}}, batch, ES)
    assert missing == [1]
    assert got == {0: "A", 2: "C"}       # not {0:"A", 1:"C"}


def test_extra_id_is_rejected():
    batch = [_s(0, "a")]
    got, _, problems = validate_response(
        {"translations": {"0": "A", "99": "?"}}, batch, ES)
    assert got == {0: "A"}
    assert any("99" in p for p in problems)


def test_reordered_response_still_maps_correctly():
    batch = [_s(0, "a"), _s(1, "b")]
    got, _, _ = validate_response({"translations": {"1": "B", "0": "A"}}, batch, ES)
    assert got == {0: "A", 1: "B"}


def test_empty_translation_rejected():
    got, missing, problems = validate_response(
        {"translations": {"0": "   "}}, [_s(0, "a")], ES)
    assert got == {} and missing == [0] and problems


def test_echo_rejected_for_non_latin_targets():
    """A "translation" identical to the English source in a different script is
    the model echoing rather than translating."""
    got, missing, _ = validate_response(
        {"translations": {"0": "the Comintern"}}, [_s(0, "the Comintern")], RU)
    assert got == {} and missing == [0]


def test_identical_output_allowed_for_latin_targets():
    """"Lenin" is legitimately "Lenin" in Spanish."""
    got, _, _ = validate_response(
        {"translations": {"0": "Lenin"}}, [_s(0, "Lenin")], ES)
    assert got == {0: "Lenin"}


def test_missing_translations_object():
    got, missing, problems = validate_response({"nope": {}}, [_s(0, "a")], ES)
    assert got == {} and missing == [0] and problems


def test_non_numeric_id_reported():
    got, _, problems = validate_response(
        {"translations": {"abc": "A"}}, [_s(0, "a")], ES)
    assert got == {} and any("abc" in p for p in problems)


def test_non_latin_set_matches_the_matrix():
    from pipeline.config import TARGETS
    codes = {t.internal for t in TARGETS}
    assert NON_LATIN <= codes


# -- response decoding -------------------------------------------------------
#
# The model reliably closes its JSON object and then sometimes keeps talking.
# Rejecting the whole response for that costs a batch: fifteen sentences get
# re-requested individually, and a sentence that fails twice is dropped from
# the track. These pin the tolerance, and pin that truncation still fails.

def test_trailing_prose_after_the_object_is_ignored():
    assert _decode_json('{"translations": {"1": "Hola"}}\n\nHope that helps!') == {
        "translations": {"1": "Hola"}
    }


def test_fenced_json_is_unwrapped():
    assert _decode_json('```json\n{"translations": {"1": "Hola"}}\n```') == {
        "translations": {"1": "Hola"}
    }


def test_bare_object_still_parses():
    assert _decode_json('{"translations": {"1": "Hola"}}') == {
        "translations": {"1": "Hola"}
    }


def test_truncated_object_still_raises():
    # A half-written object has no complete value to recover, and accepting a
    # partial translation silently would be worse than failing.
    with pytest.raises(DeepSeekError):
        _decode_json('{"translations": {"1": "Ho')


# -- the echo check ----------------------------------------------------------
#
# Byte-identical output into a non-Latin script means the model echoed rather
# than translated -- except for a single-token proper noun, which is routinely
# left in Latin script and where identity is the right answer.

def test_echoed_sentence_is_still_rejected():
    assert _looks_echoed("The state is a weapon.", "The state is a weapon.", RU)


def test_single_token_proper_noun_is_not_an_echo():
    # "Vox" into Chinese or Russian comes back as "Vox", correctly.
    assert not _looks_echoed("Vox", "Vox", RU)


def test_latin_target_is_never_an_echo():
    assert not _looks_echoed("The state is a weapon.", "The state is a weapon.", ES)


def test_a_real_translation_is_not_an_echo():
    assert not _looks_echoed("Государство", "The state", RU)
