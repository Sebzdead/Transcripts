"""Stage S6 -- glossary rendering check.

Not a translation-quality check. It asks one question: when the English source
contained a glossary term, did the agreed rendering appear in the output?

That is *terminology discipline*, and it is the only automated quality signal
available across the seven languages nobody on the team reads. It cannot tell
you a translation is good; it can tell you the archive is internally consistent
about what things are called.
"""

from __future__ import annotations

import argparse
import sys
import re
import unicodedata

from pipeline import db
from pipeline.config import ALL_LANGS, lang_by_internal, load_env, load_settings
from pipeline.ingest import load_talks

__all__ = ["normalise", "check_talk"]

# Arabic and Urdu carry optional diacritics that never survive a round trip
# intact, so they are stripped before comparison.
#
# The ranges below are ONLY marks. An earlier version used range(0x0610, 0x0653),
# which also swallows the entire Arabic alphabet (letters live at 0x0621-0x064A)
# -- every Arabic rendering normalised to the empty string, the empty string is
# contained in everything, and Arabic scored a vacuous 100%. A false pass in one
# of the seven languages nobody reads is the exact failure this stage exists to
# prevent, so the ranges are spelled out rather than approximated.
_STRIP = dict.fromkeys(
    list(range(0x0610, 0x0620))      # Quranic annotation marks
    + list(range(0x064B, 0x0660))    # harakat (fatha, damma, kasra, sukun, ...)
    + [0x0670]                       # superscript alef
    + list(range(0x06D6, 0x06ED))    # more Quranic marks
    + [0x0640]                       # tatweel (kashida) -- pure elongation
    + [0x200C, 0x200D, 0x200E, 0x200F]  # ZWNJ / ZWJ / directional marks
)


def normalise(text: str) -> str:
    """Case- and diacritic-insensitive form for comparison only."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = text.translate(_STRIP)
    return "".join(c for c in text if not unicodedata.combining(c))


def contains_term(haystack: str, needle: str) -> bool:
    """Whole-word containment for the English source side.

    Plain substring matching made `EC` match inside "b-ec-ause", so every
    sentence containing those two letters demanded the rendering of an acronym
    nobody said. Short terms are the common case in this glossary (initials,
    party abbreviations), so the boundary is not optional.
    """
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def check_talk(con, talk, langs) -> dict[str, tuple[int, int]]:
    video = con.execute("SELECT id FROM videos WHERE slug = ?", (talk.slug,)).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested")

    terms = [
        (r["term_en"], r["lang"], r["rendering"])
        for r in con.execute(
            "SELECT g.term_en, r.lang, r.rendering FROM glossary g"
            " JOIN glossary_renderings r ON r.glossary_id = g.id"
            " WHERE g.verified_at IS NOT NULL"
        )
    ]
    by_lang: dict[str, list[tuple[str, str]]] = {}
    for term_en, lang, rendering in terms:
        by_lang.setdefault(lang, []).append((term_en, rendering))

    results: dict[str, tuple[int, int]] = {}
    for lang in langs:
        pairs = by_lang.get(lang.internal, [])
        if not pairs:
            results[lang.internal] = (0, 0)
            continue
        rows = con.execute(
            "SELECT t.id, s.asr_text, s.edited_text, s.corrected_text,"
            " s.lang src_lang, t.text"
            " FROM translations t JOIN sentences s ON s.id = t.sentence_id"
            " WHERE s.video_id = ? AND t.lang = ? AND s.excluded = 0",
            (video["id"], lang.internal),
        ).fetchall()

        # Normalise and compile ONCE per language, not once per sentence per
        # term -- the naive form is O(sentences x terms) calls and takes longer
        # than the translation it is checking.
        prepared = [
            (re.compile(rf"(?<!\w){re.escape(n)}(?!\w)"), normalise(rendering))
            for term_en, rendering in pairs
            if (n := normalise(term_en))
        ]

        hits = misses = 0
        miss_ids: list[int] = []
        for row in rows:
            # A passthrough sentence was never translated, so holding it to the
            # English glossary would be meaningless.
            if row["src_lang"] == lang.internal:
                continue
            source = normalise(db.effective_text(row))
            target = normalise(row["text"])
            for pattern, rendering in prepared:
                if not pattern.search(source):
                    continue
                if rendering and rendering in target:
                    hits += 1
                else:
                    misses += 1
                    miss_ids.append(row["id"])
        results[lang.internal] = (hits, misses)
        if miss_ids:
            con.executemany(
                "UPDATE translations SET status = 'glossary_miss' WHERE id = ?",
                [(i,) for i in set(miss_ids)],
            )
    return results


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="verify", description=__doc__)
    parser.add_argument("--slug")
    parser.add_argument("--lang", action="append")
    args = parser.parse_args(argv)

    settings = load_settings()
    con = db.connect(settings.db_path)
    langs = [lang_by_internal(c) for c in args.lang] if args.lang else list(ALL_LANGS)
    for talk in load_talks(slug=args.slug):
        results = check_talk(con, talk, langs)
        print(f"{talk.slug}:")
        for code, (hits, misses) in results.items():
            total = hits + misses
            rate = (hits / total * 100) if total else 100.0
            mark = "" if rate >= 95 or not total else "   <-- below 95%"
            print(f"  {code:<4} {hits:>5}/{total:<5} {rate:5.1f}%{mark}")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
