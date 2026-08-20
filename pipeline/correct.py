"""Stage S2b -- repair attested ASR garbles before a human ever reads them.

Melia 1 gives per-word language labels, which is the only thing that separates
the Spanish, and in exchange it refuses `additional_vocab` (HTTP 400, verified
against the live API). So the glossary's `sounds_like` cannot reach ASR and
proper nouns come back mangled: Engels as "Ingalls", Meyerhold as "Meyer Hall",
*cadre base* as "al-Qaeda base". Eleven such terms were in the glossary,
verified, with correct phonetics, and were mangled anyway.

This stage fixes them afterwards instead. Like cue layout it is pure, offline
and free (I5): corrected_text is recomputed from asr_text on every run, so a
rule can be withdrawn as easily as added and the whole archive re-corrected in
seconds with no API spend. It never writes asr_text and never overrides a human
edit -- precedence is edited > corrected > asr.

**Every rule must be attested.** These come from a human proofread of all 23
SRTs, not from guesses about what a recogniser might mishear. A rule that fires
on text the speaker actually said is worse than the garble it replaces, which is
why `scope` exists: "Leibniz" is Liebknecht in the social-democracy talk and the
actual Leibniz in the enlightenment talk.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pipeline import db
from pipeline.config import load_env, load_settings
from pipeline.ingest import load_talks

__all__ = ["Rule", "load_rules", "rules_for", "build_matcher", "apply_rules", "correct_talk"]

DEFAULT_RULES = Path("corrections.tsv")
ALL = "all"


@dataclass(frozen=True)
class Rule:
    wrong: str
    right: str
    scope: str      # "all", or a single talk slug
    notes: str = ""


def load_rules(path: Path | str = DEFAULT_RULES) -> list[Rule]:
    """Read the rules file. Blank lines and `#` comments are ignored."""
    rules: list[Rule] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t")
        for n, row in enumerate(reader, start=2):
            wrong = (row.get("wrong") or "").strip()
            right = (row.get("right") or "").strip()
            if not wrong:
                continue
            if not right:
                raise SystemExit(f"{path}:{n}: rule for {wrong!r} has no replacement")
            if wrong.casefold() == right.casefold():
                raise SystemExit(f"{path}:{n}: rule for {wrong!r} replaces it with itself")
            rules.append(Rule(wrong, right, (row.get("scope") or ALL).strip() or ALL,
                              (row.get("notes") or "").strip()))
    return rules


def rules_for(rules: list[Rule], slug: str) -> list[Rule]:
    return [r for r in rules if r.scope == ALL or r.scope == slug]


def build_matcher(rules: list[Rule]) -> tuple[re.Pattern[str] | None, dict[str, Rule]]:
    """One alternation over all rules, longest pattern first.

    A single combined pass rather than one `re.sub` per rule: each character is
    consumed once, so no rule can fire on text another rule just produced. That
    makes the result independent of rule order in the file and guarantees the
    pass terminates. Longest-first gives longest-match preference at each
    position, so "Bishop Barkley" wins over a bare "Barkley".
    """
    if not rules:
        return None, {}
    ordered = sorted(rules, key=lambda r: (-len(r.wrong), r.wrong.casefold()))
    by_group: dict[str, Rule] = {}
    parts = []
    for i, rule in enumerate(ordered):
        name = f"g{i}"
        by_group[name] = rule
        # \b is wrong against a pattern starting or ending in punctuation, so
        # only anchor the side that actually begins/ends with a word character.
        left = r"\b" if rule.wrong[:1].isalnum() else ""
        right = r"\b" if rule.wrong[-1:].isalnum() else ""
        parts.append(f"(?P<{name}>{left}{re.escape(rule.wrong)}{right})")
    return re.compile("|".join(parts), re.IGNORECASE), by_group


def apply_rules(text: str, matcher, by_group) -> tuple[str, list[Rule]]:
    """Returns the corrected text and the rules that actually fired."""
    if matcher is None or not text:
        return text, []
    fired: list[Rule] = []

    def repl(m: re.Match[str]) -> str:
        rule = by_group[m.lastgroup]
        fired.append(rule)
        return rule.right

    return matcher.sub(repl, text), fired


def correct_talk(con, slug: str, rules: list[Rule], *, dry_run: bool = False):
    """Recompute corrected_text for one talk from asr_text. Returns (changed, hits)."""
    video = con.execute("SELECT id FROM videos WHERE slug = ?", (slug,)).fetchone()
    if not video:
        raise SystemExit(f"{slug}: not ingested")
    matcher, by_group = build_matcher(rules_for(rules, slug))

    updates: list[tuple] = []
    hits: dict[str, int] = {}
    for row in con.execute(
        "SELECT id, idx, asr_text, corrected_text FROM sentences WHERE video_id = ?"
        " ORDER BY idx", (video["id"],)
    ):
        new, fired = apply_rules(row["asr_text"], matcher, by_group)
        # NULL when nothing fired, so `corrected_text IS NOT NULL` means exactly
        # "a rule touched this sentence" and withdrawing a rule truly reverts it.
        value = new if fired else None
        for rule in fired:
            hits[f"{rule.wrong} -> {rule.right}"] = hits.get(f"{rule.wrong} -> {rule.right}", 0) + 1
        if value != row["corrected_text"]:
            updates.append((value, row["id"]))

    if updates and not dry_run:
        con.executemany("UPDATE sentences SET corrected_text = ? WHERE id = ?", updates)
    return len(updates), hits


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="correct", description=__doc__)
    parser.add_argument("--slug", help="one talk; default every talk in talks.toml")
    parser.add_argument("--rules", default=str(DEFAULT_RULES))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    rules = load_rules(args.rules)
    con = db.connect(settings.db_path)

    total_changed = 0
    total_hits: dict[str, int] = {}
    for talk in load_talks(slug=args.slug):
        if not con.execute("SELECT 1 FROM videos WHERE slug = ?", (talk.slug,)).fetchone():
            continue
        changed, hits = correct_talk(con, talk.slug, rules, dry_run=args.dry_run)
        total_changed += changed
        for k, v in hits.items():
            total_hits[k] = total_hits.get(k, 0) + v
        if hits:
            detail = ", ".join(f"{k} ×{v}" for k, v in sorted(hits.items()))
            print(f"{talk.slug}: {changed} sentence(s) changed -- {detail}")
        elif changed:
            print(f"{talk.slug}: {changed} sentence(s) reverted (rule withdrawn)")

    if not args.dry_run:
        con.commit()
    con.close()
    print(f"\n{len(rules)} rule(s); {total_changed} sentence(s) changed; "
          f"{sum(total_hits.values())} replacement(s)")
    if args.dry_run:
        print("dry run -- nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
