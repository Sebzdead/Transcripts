"""Stage G -- build the archive glossary from leadoff documents.

Gate 1. Nothing may be transcribed until you have signed this off, because
`additional_vocab` is a job submission parameter: a glossary change after
transcription means transcribing again.

The glossary is *global and accumulating*. Each leadoff contributes new terms;
existing terms keep their renderings untouched. "Permanent revolution" must come
out identically in Turkish in all twenty-three talks, so renderings can never be
per-talk.

Two distinct concerns share this table and must not be confused (see CONTEXT.md):
`sounds_like` exists to stop ASR mangling a term on the way *in*; `rendering`
fixes its translation on the way *out*.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from pipeline import db
from pipeline.config import TARGETS, Language, load_env, load_settings
from pipeline.deepseek import DeepSeek, DeepSeekError
from pipeline.documents import extract_text
from pipeline.ingest import load_talks

__all__ = [
    "Term",
    "current_version",
    "extract_terms",
    "additional_vocab",
    "write_tsv",
]

# Speechmatics silently drops additional_vocab entries longer than this. Silent
# is the problem -- we validate locally and fail loudly instead.
MAX_VOCAB_WORDS = 6

# Renderings shown in the TSV you verify. The other seven are generated and
# frozen but hidden, because nobody on the team reads them and a column of
# unreadable text only makes the reviewable ones harder to see.
VISIBLE_LANGS = ("es", "fr", "de", "pt", "it", "ru")

# The stable row identifier column. Deliberately not `id`: that is Indonesian's
# ISO code, and a header named `id` is indistinguishable from a rendering column.
ROW_ID = "row_id"

_EXTRACT_SYSTEM = """\
You extract glossary terms from the prepared speaking notes of a political talk.

The glossary has two purposes: stopping speech recognition from mangling unusual
words, and fixing the translation of terms that must not drift between talks.

Apply a strict test. Include a term ONLY if at least one is true:
  (a) speech recognition would plausibly mis-hear it -- an unusual surname, an
      acronym, a foreign or archaic word; or
  (b) a competent translator could reasonably choose differently from talk to
      talk, and that inconsistency would be visible to a reader.

Include:
- People, especially surnames and any name not common in English
- Organisations, parties, publications, and their acronyms
- Theoretical terms with a settled movement-specific translation that differs
  from the everyday word

Exclude -- these are the common mistakes, so check against them explicitly:
- Country, city and region names (Iran, Greenland, the European Union). Every
  translator knows these and pinning them adds noise to every later check.
- Ordinary political vocabulary: socialism, imperialism, monopoly, hegemony,
  colonialism, class struggle, capitalism, democracy and the like. These are
  dictionary words in every target language.
- Descriptive phrases that merely appear in the text: "main enemy", "the West",
  "bourgeois force", "progressive capitalism". They are not terminology.
- Production notes in the document -- timings, word counts, stage directions.

Collapse variants into ONE entry. If the text contains "multipolar world",
"multi-polarity", "multipolar world order" and "multipolar world theory", return
a single term for the concept, not four. Never return both a singular and a
plural of the same term.

For each term give:
- "term": the English form, exactly as it should appear in a transcript
- "kind": one of person, organisation, concept, place, event, publication
- "priority": 1 for names, organisations and acronyms that speech recognition
  will mangle, 2 for everything else
- "sounds_like": how the term SOUNDS, written as ordinary English spelling that
  a reader would pronounce correctly -- e.g. "gnocchi" gives ["nyohki", "nokey"].
  NO hyphens, NO syllable breaks, NO capitals for stress, NO phonetic alphabet.
  For acronyms spell the letters with periods, e.g. ["C.P.U.S.A."].
  Cover the WHOLE term, not one word of it. Give an empty list unless the term
  would genuinely be mis-heard.
- "notes": a short gloss, only where the term is ambiguous or contested

Reply with JSON: {"terms": [{"term": ..., "kind": ..., "priority": ..., \
"sounds_like": [...], "notes": ...}]}
"""

_RENDER_SYSTEM = """\
You produce the fixed translations of glossary terms for subtitle work.

These are terms from political talks, and the rendering you give will be used
for every occurrence across a twenty-three talk archive. Consistency matters
more than elegance.

Rules:
- Give the form that would appear in running speech, not a dictionary citation
- Proper names: use the established form in the target language, transliterating
  where that language's convention requires it. Do not translate a surname
- Organisations: use the established local name if one exists, otherwise
  transliterate
- Theoretical terms: use the term the movement itself uses in that language

Reply with JSON mapping each English term to its rendering:
{"renderings": {"<english term>": "<rendering>"}}
"""


@dataclass(frozen=True)
class Term:
    term_en: str
    kind: str
    priority: int
    sounds_like: tuple[str, ...]
    notes: str


# The prompt forbids these, but with reasoning disabled the model follows
# negative instructions loosely, so the rule is enforced here instead. Every
# pattern below was an actual extracted "term": 1,250,000 / 13% / 1924 /
# 30 July 1925 / Africa / a whole quoted sentence.
_REJECT = (
    re.compile(r"^[\d\s,.%£$€+-]+$"),                       # pure numbers
    re.compile(r"^(1[6-9]|20)\d{2}s?$"),                     # bare years
    re.compile(r"^\d{1,2}\s+\w+\s+(1[6-9]|20)\d{2}$", re.I),  # dates
    re.compile(r"^\d+([.,]\d+)*\s*(%|per\s*cent)$", re.I),   # percentages
)

# Deliberately looser than MAX_VOCAB_WORDS. That six-word cap is Speechmatics'
# and is enforced in `additional_vocab`; applying it here as well would reject
# legitimate book titles ("Contribution to the Critique of Political Economy")
# while doing nothing about the actual problem, which is quoted sentences.
MAX_TERM_WORDS = 8


def is_useful_term(term: str) -> bool:
    """Reject what a translator never needed pinned in the first place.

    A glossary entry costs twice: it takes space in the prompt for every batch
    containing it, and it makes S6 report a "miss" whenever the rendering does
    not appear -- so noise here degrades the one automated quality signal that
    works across the languages nobody reads.
    """
    t = term.strip()
    if not t or len(t) < 2:
        return False
    if len(t.split()) > MAX_TERM_WORDS:
        return False          # a quoted sentence, not a term
    return not any(p.match(t) for p in _REJECT)


def normalise_sounds_like(value: str) -> str:
    """Coerce a pronunciation into the format Speechmatics actually wants.

    Their examples are plain phonetic spellings -- "nyohki", "nokey" -- not the
    dictionary notation models like to produce ("ah-leh-SAHN-dro"). Hyphens mark
    syllables inside a word, so they are removed rather than turned into spaces;
    stress capitals carry no meaning here and only risk a literal match.

    Acronym spellings written with periods ("C.E.O.") are left alone: that form
    appears verbatim in the Speechmatics documentation.
    """
    text = value.strip()
    if not text:
        return ""
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", text):
        return text.upper()
    text = text.replace("-", "").replace("_", "")
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


# --------------------------------------------------------------------------- #
# Version
# --------------------------------------------------------------------------- #


def current_version(con: sqlite3.Connection) -> str:
    """Content hash of the verified glossary.

    Derived rather than hand-incremented: a version you must remember to bump is
    a version that will eventually be wrong, and this one participates in every
    translation cache key (I4). Only verified terms count, so generating
    renderings does not invalidate anything until you have signed them off.
    """
    rows = con.execute(
        "SELECT g.term_en, r.lang, r.rendering FROM glossary g"
        " LEFT JOIN glossary_renderings r ON r.glossary_id = g.id"
        " WHERE g.verified_at IS NOT NULL"
        " ORDER BY g.term_en, r.lang"
    ).fetchall()
    if not rows:
        return "g-empty"
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row[0]}\x1f{row[1] or ''}\x1f{row[2] or ''}\x1e".encode())
    return "g-" + digest.hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


def chunk_document(text: str, target_words: int = 1200) -> list[str]:
    """Split a leadoff into chunks on paragraph boundaries.

    Extraction runs per chunk rather than over the whole document: it keeps each
    response well inside the token budget, and it measurably improves recall --
    asked for every term in six thousand words at once, the model skims.
    """
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for para in text.split("\n\n"):
        words = len(para.split())
        if count and count + words > target_words:
            chunks.append("\n\n".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def extract_terms(client: DeepSeek, text: str) -> list[Term]:
    """Pull candidate terms out of one leadoff document."""
    raw_terms: list[dict] = []
    failed = 0
    for chunk in chunk_document(text):
        try:
            payload = client.json_chat(_EXTRACT_SYSTEM, chunk)
        except DeepSeekError as exc:
            # A model that loops on one passage must not cost us the other
            # seventeen talks. The glossary is additive and re-runnable, so a
            # lost chunk is a few missing terms, not a broken archive.
            failed += 1
            print(f"    chunk skipped: {str(exc)[:140]}", file=sys.stderr)
            continue
        raw_terms.extend(payload.get("terms") or [])
    if failed:
        print(f"    {failed} chunk(s) failed; re-run `glossary build` to retry them",
              file=sys.stderr)

    terms: list[Term] = []
    seen: set[str] = set()
    for raw in raw_terms:
        name = (raw.get("term") or "").strip()
        if not name or name.casefold() in seen or not is_useful_term(name):
            continue
        seen.add(name.casefold())
        sounds = tuple(
            dict.fromkeys(
                n for s in (raw.get("sounds_like") or [])
                if s and (n := normalise_sounds_like(str(s)))
            )
        )
        terms.append(
            Term(
                term_en=name,
                kind=(raw.get("kind") or "concept").strip().lower(),
                priority=2 if raw.get("priority") not in (1, "1") else 1,
                sounds_like=sounds,
                notes=(raw.get("notes") or "").strip(),
            )
        )
    return terms


def generate_renderings(
    client: DeepSeek, terms: list[str], lang: Language
) -> dict[str, str]:
    """One call per language over the whole term list.

    Per-language rather than per-term so the model sees the full set at once and
    stays internally consistent -- neighbouring terms in the same theoretical
    vocabulary should not drift apart.
    """
    user = (
        f"Target language: {lang.prompt_name}\n"
        f"Register: {lang.register}\n\n"
        "Terms:\n" + "\n".join(f"- {t}" for t in terms)
    )
    payload = client.json_chat(_RENDER_SYSTEM, user)
    got = payload.get("renderings") or {}
    return {t: str(got[t]).strip() for t in terms if got.get(t)}


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def upsert_terms(con: sqlite3.Connection, terms: list[Term], slug: str) -> tuple[int, int]:
    """Insert new terms; leave existing ones alone. Returns (added, skipped)."""
    added = skipped = 0
    version = db.now()
    for term in terms:
        existing = con.execute(
            "SELECT id FROM glossary WHERE term_en = ? COLLATE NOCASE", (term.term_en,)
        ).fetchone()
        if existing:
            skipped += 1
            continue
        con.execute(
            "INSERT INTO glossary (term_en, priority, sounds_like, notes,"
            " source_slug, version) VALUES (?,?,?,?,?,?)",
            (
                term.term_en,
                term.priority,
                json.dumps(list(term.sounds_like)) if term.sounds_like else None,
                f"[{term.kind}] {term.notes}".strip() if term.notes else f"[{term.kind}]",
                slug,
                version,
            ),
        )
        added += 1
    return added, skipped


def store_renderings(con: sqlite3.Connection, lang: str, renderings: dict[str, str]) -> int:
    stored = 0
    for term_en, rendering in renderings.items():
        row = con.execute(
            "SELECT id FROM glossary WHERE term_en = ? COLLATE NOCASE", (term_en,)
        ).fetchone()
        if not row:
            continue
        con.execute(
            "INSERT INTO glossary_renderings (glossary_id, lang, rendering)"
            " VALUES (?,?,?) ON CONFLICT(glossary_id, lang) DO UPDATE"
            " SET rendering = excluded.rendering",
            (row["id"], lang, rendering),
        )
        stored += 1
    return stored


# --------------------------------------------------------------------------- #
# additional_vocab
# --------------------------------------------------------------------------- #


def additional_vocab(con: sqlite3.Connection) -> list[dict[str, object]]:
    """The `additional_vocab` block for a Speechmatics job.

    Every verified term goes in -- the 1,000-entry cap is far more headroom than
    this archive will use, and a term first seen in the Mao leadoff may well be
    spoken during the Multipolarity discussion.

    Terms longer than MAX_VOCAB_WORDS are left out and reported. The six-word cap
    belongs to *this function*, not to the glossary: "The Economic and
    Philosophical Manuscripts of 1844" is useless as ASR vocab and valuable as a
    translation term, and refusing the whole glossary over it would delete a real
    entry to satisfy a constraint that only applies here. What the report guards
    against is Speechmatics dropping them *silently*; counted and printed is not
    silent.
    """
    rows = con.execute(
        "SELECT term_en, sounds_like FROM glossary"
        " WHERE verified_at IS NOT NULL ORDER BY priority, term_en"
    ).fetchall()
    entries: list[dict[str, object]] = []
    overlong: list[str] = []
    for row in rows:
        if len(row["term_en"].split()) > MAX_VOCAB_WORDS:
            overlong.append(row["term_en"])
            continue
        entry: dict[str, object] = {"content": row["term_en"]}
        if row["sounds_like"]:
            sounds = [s for s in json.loads(row["sounds_like"])
                      if len(s.split()) <= MAX_VOCAB_WORDS]
            if sounds:
                entry["sounds_like"] = sounds
        entries.append(entry)
    if overlong:
        print(
            f"  note: {len(overlong)} glossary term(s) exceed {MAX_VOCAB_WORDS} words "
            f"and are not submitted as ASR vocab. They remain in the glossary and "
            f"still fix translation and verification:\n    "
            + "\n    ".join(overlong),
            file=sys.stderr,
        )
    if len(entries) > 1000:
        raise ValueError(
            f"additional_vocab has {len(entries)} entries; Speechmatics caps it at 1000"
        )
    return entries


# --------------------------------------------------------------------------- #
# TSV
# --------------------------------------------------------------------------- #


def read_tsv(
    con: sqlite3.Connection, path: Path
) -> tuple[int, int, list[str], list[tuple[str, str]]]:
    """Apply your edits from the TSV back into the archive.

    Gate 1 is only a real gate if correcting a rendering in the file changes
    anything. Returns (renderings changed, sounds_like changed, dropped, renamed).

    A term you delete from the file is deleted from the glossary -- that is the
    natural way to strike one out, and it is why this reports what it removed
    rather than doing it quietly.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path} is empty")
    header = lines[0].split("\t")
    try:
        term_col = header.index("term_en")
        sounds_col = header.index("sounds_like")
    except ValueError as exc:
        raise ValueError(f"{path}: missing required column ({exc})") from None
    # Rows are identified by `id`, not by their text. Matching on term_en would
    # read a corrected spelling -- "Alessandro" to the presenter's actual name --
    # as deleting one term and inventing another.
    if ROW_ID in header:
        id_col = header.index(ROW_ID)
    elif header and header[0] == "id":
        # A file written before the collision was found. A rendering column is
        # never first, so a leading `id` is the row identifier, not Indonesian.
        id_col = 0
    else:
        id_col = None
    # Exclude the identifier column by POSITION as well as by name. Matching
    # header text alone is what let a column called `id` be read as Indonesian.
    lang_cols = {
        i: name for i, name in enumerate(header)
        if name in {t.internal for t in TARGETS} and i != id_col
    }

    changed_r = changed_s = 0
    seen: set[int] = set()
    renamed: list[tuple[str, str]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        # Trailing empty columns get stripped by spreadsheets and editors; pad
        # rather than reject, so a round trip through Excel is survivable.
        cells = line.split("\t")
        cells += [""] * (len(header) - len(cells))
        term_en = cells[term_col].strip()
        if not term_en:
            continue
        row = None
        if id_col is not None and cells[id_col].strip().isdigit():
            row = con.execute(
                "SELECT id, term_en, sounds_like FROM glossary WHERE id = ?",
                (int(cells[id_col].strip()),),
            ).fetchone()
        if row is None:
            row = con.execute(
                "SELECT id, term_en, sounds_like FROM glossary"
                " WHERE term_en = ? COLLATE NOCASE", (term_en,),
            ).fetchone()
        if not row:
            continue
        seen.add(row["id"])

        if row["term_en"] != term_en:
            con.execute("UPDATE glossary SET term_en = ? WHERE id = ?",
                        (term_en, row["id"]))
            renamed.append((row["term_en"], term_en))

        sounds = [
            n for s in cells[sounds_col].split(",")
            if (n := normalise_sounds_like(s))
        ]
        stored = json.loads(row["sounds_like"]) if row["sounds_like"] else []
        if sounds != stored:
            con.execute(
                "UPDATE glossary SET sounds_like = ? WHERE id = ?",
                (json.dumps(sounds) if sounds else None, row["id"]),
            )
            changed_s += 1

        for i, lang in lang_cols.items():
            value = cells[i].strip()
            if not value:
                continue
            existing = con.execute(
                "SELECT rendering FROM glossary_renderings WHERE glossary_id = ?"
                " AND lang = ?", (row["id"], lang),
            ).fetchone()
            if existing and existing["rendering"] == value:
                continue
            con.execute(
                "INSERT INTO glossary_renderings (glossary_id, lang, rendering)"
                " VALUES (?,?,?) ON CONFLICT(glossary_id, lang) DO UPDATE"
                " SET rendering = excluded.rendering",
                (row["id"], lang, value),
            )
            changed_r += 1

    gone = [
        (r["id"], r["term_en"])
        for r in con.execute("SELECT id, term_en FROM glossary ORDER BY term_en")
        if r["id"] not in seen
    ]
    for gid, _ in gone:
        con.execute("DELETE FROM glossary_renderings WHERE glossary_id = ?", (gid,))
        con.execute("DELETE FROM glossary WHERE id = ?", (gid,))

    return changed_r, changed_s, [t for _, t in gone], renamed


def write_tsv(con: sqlite3.Connection, path: Path, *, all_langs: bool = False) -> int:
    langs = tuple(t.internal for t in TARGETS) if all_langs else VISIBLE_LANGS
    # `row_id` first and never edited: it is what lets you correct a term's
    # spelling without the read-back mistaking the correction for a deletion.
    #
    # NOT named `id` -- `id` is Indonesian's language code, so a column called
    # that collides with a rendering column, and the read-back wrote each term's
    # numeric row id in as its Indonesian translation. Indonesian is one of the
    # seven languages nobody on the team reads, so it would have shipped.
    header = [ROW_ID, "term_en", "priority", "kind", "sounds_like", "source", "verified",
              *langs]
    rows = con.execute(
        "SELECT id, term_en, priority, notes, sounds_like, source_slug, verified_at"
        " FROM glossary ORDER BY priority, term_en"
    ).fetchall()

    lines = ["\t".join(header)]
    for row in rows:
        renderings = {
            r["lang"]: r["rendering"]
            for r in con.execute(
                "SELECT lang, rendering FROM glossary_renderings WHERE glossary_id = ?",
                (row["id"],),
            )
        }
        notes = row["notes"] or ""
        kind = notes[1:notes.index("]")] if notes.startswith("[") and "]" in notes else ""
        sounds = ", ".join(json.loads(row["sounds_like"])) if row["sounds_like"] else ""
        lines.append(
            "\t".join(
                [
                    str(row["id"]),
                    row["term_en"],
                    str(row["priority"]),
                    kind,
                    sounds,
                    row["source_slug"] or "",
                    "yes" if row["verified_at"] else "",
                    *(renderings.get(code, "") for code in langs),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def cmd_build(args: argparse.Namespace) -> int:
    settings = load_settings()
    con = db.connect(settings.db_path)
    client = DeepSeek(model=settings.translate_model,
                      thinking=settings.translate_thinking)

    if args.reset:
        verified = con.execute(
            "SELECT count(*) FROM glossary WHERE verified_at IS NOT NULL"
        ).fetchone()[0]
        if verified and not args.force:
            print(
                f"refusing to reset: {verified} term(s) are already verified, and "
                f"discarding them would throw away your review. Pass --force if "
                f"that is what you want.", file=sys.stderr,
            )
            return 1
        con.execute("DELETE FROM glossary_renderings")
        con.execute("DELETE FROM glossary")
        print("glossary cleared")

    for talk in load_talks(slug=args.slug):
        if not talk.leadoff:
            print(f"{talk.slug}: no leadoff document, skipping")
            continue
        if not talk.leadoff.exists():
            print(f"{talk.slug}: leadoff not found at {talk.leadoff}", file=sys.stderr)
            return 1
        text = extract_text(talk.leadoff)
        print(f"{talk.slug}: {len(text.split()):,} words from {talk.leadoff.name}")
        try:
            terms = extract_terms(client, text)
        except Exception as exc:  # noqa: BLE001 - one talk must not stop the rest
            print(f"  FAILED: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr)
            continue
        added, skipped = upsert_terms(con, terms, talk.slug)
        print(f"  {len(terms)} extracted -> {added} new, {skipped} already known")

    pending = [
        r["term_en"]
        for r in con.execute(
            "SELECT g.term_en FROM glossary g WHERE NOT EXISTS ("
            "  SELECT 1 FROM glossary_renderings r WHERE r.glossary_id = g.id"
            ") ORDER BY g.term_en"
        )
    ]
    if pending and not args.no_renderings:
        print(f"\ngenerating renderings for {len(pending)} term(s) x 13 languages")
        for lang in TARGETS:
            renderings = generate_renderings(client, pending, lang)
            stored = store_renderings(con, lang.internal, renderings)
            missing = len(pending) - stored
            note = f"  ({missing} missing)" if missing else ""
            print(f"  {lang.internal:<4} {stored}/{len(pending)}{note}")

    out = Path(args.out)
    count = write_tsv(con, out, all_langs=args.all_langs)
    print(f"\n{client.usage}")
    print(f"wrote {out} -- {count} terms")
    print(f"\nGATE 1: review {out}, then run `glossary verify` to unblock ASR.")
    con.close()
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    settings = load_settings()
    con = db.connect(settings.db_path)
    path = Path(args.tsv)
    if not path.exists():
        print(f"{path} not found -- run `glossary build` first", file=sys.stderr)
        return 1

    changed_r, changed_s, dropped, renamed = read_tsv(con, path)
    if changed_r or changed_s:
        print(f"applied your edits: {changed_r} rendering(s), "
              f"{changed_s} sounds_like change(s)")
    for old, new in renamed:
        print(f"renamed: {old!r} -> {new!r}")
    if dropped:
        print(f"removed {len(dropped)} term(s) you deleted from the file:")
        for term in dropped[:10]:
            print(f"  - {term}")
        if len(dropped) > 10:
            print(f"  ... and {len(dropped) - 10} more")

    stamp = db.now()
    n = con.execute(
        "UPDATE glossary SET verified_at = ? WHERE verified_at IS NULL", (stamp,)
    ).rowcount
    try:
        vocab = additional_vocab(con)
    except ValueError as exc:
        print(f"\nrefusing to verify:\n{exc}", file=sys.stderr)
        con.execute("UPDATE glossary SET verified_at = NULL WHERE verified_at = ?", (stamp,))
        return 1

    print(f"\nverified {n} new term(s); glossary_version = {current_version(con)}")
    print(f"additional_vocab: {len(vocab)} entries, "
          f"{sum(1 for e in vocab if 'sounds_like' in e)} with sounds_like")
    write_tsv(con, path, all_langs=args.all_langs)
    print("ASR is unblocked.")
    con.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    # These stages run for minutes against a slow API. Python block-buffers
    # stdout when it is not a tty, which makes a redirected run look hung.
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="glossary", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="extract terms and generate renderings")
    build.add_argument("--slug", help="one talk; default all in talks.toml")
    build.add_argument("--out", default="glossary.tsv")
    build.add_argument("--all-langs", action="store_true", help="show all 13 renderings")
    build.add_argument("--no-renderings", action="store_true", help="extract terms only")
    build.add_argument("--reset", action="store_true", help="discard the glossary first")
    build.add_argument("--force", action="store_true", help="allow --reset to drop verified terms")
    build.set_defaults(func=cmd_build)

    verify = sub.add_parser(
        "verify", help="apply your TSV edits and sign the glossary off; unblocks ASR"
    )
    verify.add_argument("--tsv", default="glossary.tsv")
    verify.add_argument("--all-langs", action="store_true")
    verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
