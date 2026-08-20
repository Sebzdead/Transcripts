"""Invariant tests for the S2b correction stage. No API keys, no network."""

from __future__ import annotations

import pytest

from pipeline import db
from pipeline.correct import (
    Rule,
    apply_rules,
    build_matcher,
    correct_talk,
    load_rules,
    rules_for,
)


def _apply(text, rules, slug="any"):
    matcher, groups = build_matcher(rules_for(rules, slug))
    return apply_rules(text, matcher, groups)


R = [
    Rule("Ingalls", "Engels", "all"),
    Rule("Meyer Hall", "Meyerhold", "all"),
    Rule("Bishop Barkley", "Bishop Berkeley", "all"),
    Rule("al-Qaeda base", "cadre base", "all"),
    Rule("Leibniz", "Liebknecht", "social-democracy"),
]


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #


def test_single_word_is_replaced():
    assert _apply("Ingalls studied pre-state societies.", R)[0] == (
        "Engels studied pre-state societies."
    )


def test_multi_word_phrase_is_replaced():
    assert _apply("collaborated with Meyer Hall and others", R)[0] == (
        "collaborated with Meyerhold and others"
    )


def test_match_is_case_insensitive_but_replacement_keeps_its_own_case():
    assert _apply("INGALLS wrote it.", R)[0] == "Engels wrote it."


def test_word_boundaries_are_respected():
    """The verify stage learned this the hard way: naive substring matching made
    'EC' fire inside 'because'."""
    assert _apply("Ingallsworth is a place.", R)[0] == "Ingallsworth is a place."


def test_pattern_with_punctuation_still_matches():
    assert _apply("strengthen our al-Qaeda base today", R)[0] == (
        "strengthen our cadre base today"
    )


def test_longest_pattern_wins():
    rules = [Rule("Barkley", "Berkeley", "all"), Rule("Bishop Barkley", "Bishop Berkeley", "all")]
    assert _apply("Bishop Barkley argued", rules)[0] == "Bishop Berkeley argued"


def test_result_is_independent_of_rule_order():
    a = [Rule("Barkley", "Berkeley", "all"), Rule("Bishop Barkley", "Bishop Berkeley", "all")]
    assert _apply("Bishop Barkley", a)[0] == _apply("Bishop Barkley", list(reversed(a)))[0]


def test_a_rule_cannot_fire_on_what_another_rule_produced():
    """Single combined pass: each character is consumed once, so replacing
    'Ingalls' with 'Engels' cannot then trigger an 'Engels' rule."""
    rules = [Rule("Ingalls", "Engels", "all"), Rule("Engels", "WRONG", "all")]
    assert _apply("Ingalls", rules)[0] == "Engels"


def test_nothing_matched_leaves_text_identical():
    text = "A sentence with no garbles in it."
    assert _apply(text, R)[0] == text
    assert _apply(text, R)[1] == []


def test_fired_rules_are_reported():
    _, fired = _apply("Ingalls and Meyer Hall", R)
    assert {f.right for f in fired} == {"Engels", "Meyerhold"}


def test_empty_ruleset_is_a_no_op():
    assert _apply("anything at all", [])[0] == "anything at all"


# --------------------------------------------------------------------------- #
# Scope -- the reason a rule can be a real word elsewhere
# --------------------------------------------------------------------------- #


def test_scoped_rule_fires_inside_its_talk():
    assert _apply("men like Leibniz", R, "social-democracy")[0] == "men like Liebknecht"


def test_scoped_rule_does_not_fire_elsewhere():
    """The actual Leibniz belongs to the enlightenment talk."""
    assert _apply("men like Leibniz", R, "enlightenment")[0] == "men like Leibniz"


# --------------------------------------------------------------------------- #
# Database behaviour
# --------------------------------------------------------------------------- #


@pytest.fixture()
def con(tmp_path):
    c = db.connect(tmp_path / "c.db")
    c.execute(
        "INSERT INTO videos (id, slug, title, source_path, audio_path, audio_sha256,"
        " duration_s, created_at) VALUES (1,'t','T','s','a','h',10,'now')"
    )
    for i, text in enumerate(["Ingalls wrote it.", "Nothing wrong here.", "Meyer Hall died."]):
        c.execute(
            "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s, lang)"
            " VALUES (1,?,?,?,?,'en')", (i, text, i, i + 1),
        )
    yield c
    c.close()


def _texts(con, col="corrected_text"):
    return [r[0] for r in con.execute(f"SELECT {col} FROM sentences ORDER BY idx")]


def test_correct_writes_only_the_sentences_a_rule_touched(con):
    changed, hits = correct_talk(con, "t", R)
    assert changed == 2
    assert _texts(con) == ["Engels wrote it.", None, "Meyerhold died."]
    assert sum(hits.values()) == 2


def test_asr_text_is_never_modified(con):
    correct_talk(con, "t", R)
    assert _texts(con, "asr_text") == [
        "Ingalls wrote it.", "Nothing wrong here.", "Meyer Hall died."
    ]


def test_rerunning_is_idempotent(con):
    correct_talk(con, "t", R)
    changed, _ = correct_talk(con, "t", R)
    assert changed == 0


def test_withdrawing_a_rule_reverts_the_sentence(con):
    """corrected_text is recomputed from asr_text every run, so a rule can be
    taken back as easily as added -- the property that makes this stage safe."""
    correct_talk(con, "t", R)
    changed, _ = correct_talk(con, "t", [r for r in R if r.right != "Engels"])
    assert changed == 1
    assert _texts(con) == [None, None, "Meyerhold died."]


def test_correct_is_recomputed_not_accumulated(con):
    """Running against a rule whose output would itself match must not compound."""
    correct_talk(con, "t", R)
    correct_talk(con, "t", R)
    assert _texts(con)[0] == "Engels wrote it."


def test_dry_run_writes_nothing(con):
    changed, hits = correct_talk(con, "t", R, dry_run=True)
    assert changed == 2 and sum(hits.values()) == 2
    assert _texts(con) == [None, None, None]


def test_unknown_slug_is_refused(con):
    with pytest.raises(SystemExit):
        correct_talk(con, "nope", R)


# --------------------------------------------------------------------------- #
# Precedence -- edited > corrected > asr
# --------------------------------------------------------------------------- #


def test_effective_text_prefers_a_human_edit(con):
    correct_talk(con, "t", R)
    con.execute("UPDATE sentences SET edited_text = 'Human wins.' WHERE idx = 0")
    row = con.execute(
        "SELECT asr_text, edited_text, corrected_text FROM sentences WHERE idx = 0"
    ).fetchone()
    assert db.effective_text(row) == "Human wins."


def test_effective_text_falls_back_to_the_correction(con):
    correct_talk(con, "t", R)
    row = con.execute(
        "SELECT asr_text, edited_text, corrected_text FROM sentences WHERE idx = 0"
    ).fetchone()
    assert db.effective_text(row) == "Engels wrote it."


def test_effective_text_falls_back_to_asr(con):
    row = con.execute(
        "SELECT asr_text, edited_text, corrected_text FROM sentences WHERE idx = 1"
    ).fetchone()
    assert db.effective_text(row) == "Nothing wrong here."


def test_effective_text_works_on_a_row_without_the_column(con):
    """Some queries select only asr_text/edited_text; the helper must not raise."""
    row = con.execute("SELECT asr_text, edited_text FROM sentences WHERE idx = 1").fetchone()
    assert db.effective_text(row) == "Nothing wrong here."


# --------------------------------------------------------------------------- #
# The shipped rules file
# --------------------------------------------------------------------------- #


def test_shipped_rules_load():
    rules = load_rules()
    assert len(rules) > 30


def test_no_shipped_rule_is_a_no_op():
    for rule in load_rules():
        assert rule.wrong.casefold() != rule.right.casefold()


def test_no_shipped_rule_output_is_matched_by_another_rule():
    """A rule whose replacement another rule would rewrite means the pair is
    ambiguous; the single-pass design hides it, so assert it never arises."""
    rules = load_rules()
    for rule in rules:
        others = [r for r in rules if r is not rule and (r.scope == "all" or r.scope == rule.scope)]
        matcher, groups = build_matcher(others)
        assert apply_rules(rule.right, matcher, groups)[1] == [], rule
