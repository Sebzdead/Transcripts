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
import unicodedata

from pipeline import db
from pipeline.config import ALL_LANGS, lang_by_internal, load_env, load_settings
from pipeline.ingest import load_talks

__all__ = ["normalise", "check_talk"]

# Arabic and Urdu carry optional diacritics that never survive a round trip
# intact, and Unicode offers several encodings of the same grapheme. Comparing
# raw strings would report misses that are not misses.
_STRIP = dict.fromkeys(
    [c for c in range(0x0610, 0x0653)] + [0x064B, 0x0670, 0x200C, 0x200D]
)


def normalise(text: str) -> str:
    """Case- and diacritic-insensitive form for comparison only."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = text.translate(_STRIP)
    return "".join(c for c in text if not unicodedata.combining(c))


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
            "SELECT t.id, s.asr_text, s.edited_text, s.lang src_lang, t.text"
            " FROM translations t JOIN sentences s ON s.id = t.sentence_id"
            " WHERE s.video_id = ? AND t.lang = ? AND s.excluded = 0",
            (video["id"], lang.internal),
        ).fetchall()

        hits = misses = 0
        miss_ids: list[int] = []
        for row in rows:
            # A passthrough sentence was never translated, so holding it to the
            # English glossary would be meaningless.
            if row["src_lang"] == lang.internal:
                continue
            source = normalise(row["edited_text"] or row["asr_text"])
            target = normalise(row["text"])
            for term_en, rendering in pairs:
                if normalise(term_en) not in source:
                    continue
                if normalise(rendering) in target:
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
