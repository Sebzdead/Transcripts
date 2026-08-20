"""Stage S5 -- DeepSeek translation into the thirteen targets.

Three things here are load-bearing and worth reading before changing anything.

**Ids, never positions.** The model returns a JSON object keyed by sentence id
and the id set is validated exactly. Zipping a response array against the input
array is the most common failure in batch LLM translation: one dropped or split
segment silently shifts every subsequent line onto the wrong timestamp, and that
survives all the way to publication.

**Context is source-side.** Each batch carries the preceding sentences from the
*transcript*, not from previous translations, so batches do not depend on each
other and run concurrently. The spec assumed otherwise and serialised each
language; that would be two hours per language on this corpus rather than
minutes.

**Same language means passthrough.** A Spanish sentence in the `es` track is
already Spanish. It is copied verbatim rather than round-tripped through a
translator, which would paraphrase it for no reason.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from pipeline import db
from pipeline.config import (
    PROMPT_VERSION,
    ALL_LANGS,
    Language,
    lang_by_internal,
    load_env,
    load_settings,
)
from pipeline.deepseek import DeepSeek, DeepSeekError
from pipeline.glossary import current_version
from pipeline.ingest import load_talks

__all__ = ["cache_key", "build_messages", "validate_response", "translate_talk"]

# Targets written in a non-Latin script. A "translation" byte-identical to
# English source is a reliable sign the model echoed rather than translated --
# but only where the scripts differ, since "Lenin" is legitimately "Lenin" in
# Spanish.
NON_LATIN = frozenset({"cmn", "hi", "bn", "ur", "ar", "ru"})

# Above this many characters per second a cue cannot be read comfortably, so the
# model is told the budget up front. Cheaper than discovering it at S7 and
# retranslating.
CPS_PRESSURE = 17.0

# Sentences with nothing to translate. A bare number, an initial, or a URL reads
# identically in all fourteen tracks, and asking the model to "translate" one is
# where it returns malformed JSON -- every persistent failure in the first full
# run was one of these ("172.", "26.5%.", "W.", "wellreadlinebooks.com.").
_NOTHING_TO_TRANSLATE = re.compile(
    r"^[\W\d]*$"                       # digits, punctuation, symbols only
    r"|^\w\.?$"                        # a single letter or initial
    r"|^\S+\.(com|org|net|co\.uk)\.?$",  # a bare URL
    re.IGNORECASE,
)


def is_translatable(text: str) -> bool:
    return not _NOTHING_TO_TRANSLATE.match(text.strip())

_SYSTEM = """\
You translate subtitles for a recorded political conference.

Target language: {prompt_name}
{register}

Rules:
- Translate the register of spoken political address, not literary prose.
- Keep each translation close to the length of its source. These become
  subtitles and a long rendering cannot be read in the time available.
- Preserve proper nouns and organisation names as given in the glossary.
- Do not add, explain, merge or split sentences. One source sentence produces
  exactly one translation.
- Sentences marked CONTEXT are there only so you can resolve pronouns and
  references. Do NOT translate them.

Reply with a JSON object mapping each id to its translation, and nothing else:
{{"translations": {{"<id>": "<translation>"}}}}
"""


@dataclass
class Stats:
    translated: int = 0
    cached: int = 0
    passthrough: int = 0
    failed: int = 0
    retried: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **kw: int) -> None:
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)


# --------------------------------------------------------------------------- #
# Cache key (I4)
# --------------------------------------------------------------------------- #


def cache_key(
    source_text: str, lang: str, glossary_version: str, prompt_version: str, model: str
) -> str:
    """A pure function of exactly five things.

    Any change to any of them invalidates cleanly and globally: a prompt edit
    invalidates everything, a glossary bump invalidates everything, and one
    edited English sentence invalidates exactly thirteen translations.
    """
    raw = "\x1f".join([source_text, lang, glossary_version, prompt_version, model])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


def _glossary_block(terms: dict[str, str], texts: list[str]) -> str:
    """Only the terms actually present in this batch.

    Sending the whole glossary every time would bury the relevant entries and
    cost tokens for no benefit.
    """
    joined = " ".join(texts).casefold()
    hits = sorted(
        (en, tgt) for en, tgt in terms.items()
        if en.casefold() in joined
    )
    if not hits:
        return ""
    lines = "\n".join(f"  {en} -> {tgt}" for en, tgt in hits)
    return f"Use these renderings exactly:\n{lines}\n\n"


def build_messages(
    lang: Language,
    batch: list[dict],
    context: list[dict],
    terms: dict[str, str],
) -> tuple[str, str]:
    """Returns (system, user).

    The system message is byte-stable for a whole language run so it lands in
    DeepSeek's prefix cache, where input tokens are ~50x cheaper. Everything
    that varies per batch lives in the user message.
    """
    system = _SYSTEM.format(prompt_name=lang.prompt_name, register=lang.register)

    parts: list[str] = [_glossary_block(terms, [s["text"] for s in batch])]
    if context:
        parts.append(
            "CONTEXT (do not translate, for reference only):\n"
            + "\n".join(f"  {s['text']}" for s in context)
            + "\n\n"
        )
    parts.append("Translate these:\n")
    for s in batch:
        limit = ""
        span = max(s["end_s"] - s["start_s"], 0.1)
        if len(s["text"]) / span > CPS_PRESSURE:
            budget = int(span * CPS_PRESSURE)
            limit = f"  [must fit {budget} characters or fewer]"
        parts.append(f'{s["idx"]}: {s["text"]}{limit}\n')
    return system, "".join(parts)


# --------------------------------------------------------------------------- #
# Response validation
# --------------------------------------------------------------------------- #


def validate_response(
    payload: dict[str, Any], batch: list[dict], lang: Language
) -> tuple[dict[int, str], list[int], list[str]]:
    """Returns (accepted, missing ids, problems).

    Never zips. Every translation is matched to the id the model returned, and
    ids that are absent are retried individually rather than guessed at.
    """
    raw = payload.get("translations")
    if not isinstance(raw, dict):
        return {}, [s["idx"] for s in batch], ["response has no 'translations' object"]

    wanted = {s["idx"]: s for s in batch}
    accepted: dict[int, str] = {}
    problems: list[str] = []

    for key, value in raw.items():
        try:
            idx = int(str(key).strip())
        except ValueError:
            problems.append(f"non-numeric id {key!r}")
            continue
        if idx not in wanted:
            problems.append(f"id {idx} was not in this batch")
            continue
        text = str(value).strip()
        if not text:
            problems.append(f"id {idx} came back empty")
            continue
        if _looks_echoed(text, wanted[idx]["text"], lang):
            problems.append(f"id {idx} echoed the source instead of translating")
            continue
        accepted[idx] = text

    missing = [s["idx"] for s in batch if s["idx"] not in accepted]
    return accepted, missing, problems


# --------------------------------------------------------------------------- #
# Stage
# --------------------------------------------------------------------------- #


def _load_terms(con, lang: str) -> dict[str, str]:
    return {
        r["term_en"]: r["rendering"]
        for r in con.execute(
            "SELECT g.term_en, r.rendering FROM glossary g"
            " JOIN glossary_renderings r ON r.glossary_id = g.id"
            " WHERE r.lang = ? AND g.verified_at IS NOT NULL", (lang,),
        )
    }


def _batches(sentences: list[dict], size: int, context_n: int) -> list[tuple[list, list]]:
    out = []
    for i in range(0, len(sentences), size):
        batch = sentences[i:i + size]
        out.append((batch, sentences[max(0, i - context_n):i]))
    return out


def translate_talk(con, talk, lang: Language, settings, client: DeepSeek) -> Stats:
    video = con.execute(
        "SELECT id, approved_at FROM videos WHERE slug = ?", (talk.slug,)
    ).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested")
    if not video["approved_at"]:
        raise SystemExit(
            f"{talk.slug}: not approved. An error in the transcript multiplies by\n"
            f"  fourteen, so translation refuses to spend on unreviewed text (I2).\n"
            f"  Run `python -m pipeline.transcript approve --slug {talk.slug}`."
        )

    gversion = current_version(con)
    # The thinking mode is part of the model's identity for caching purposes: it
    # changes the output materially, so a translation produced with reasoning on
    # must not be reused when it is off (I4).
    model = f"{settings.translate_model}:{settings.translate_thinking}"
    sentences = [
        {
            "id": r["id"], "idx": r["idx"],
            "text": db.effective_text(r),
            "start_s": r["start_s"], "end_s": r["end_s"], "lang": r["lang"],
        }
        for r in con.execute(
            "SELECT id, idx, asr_text, edited_text, corrected_text, start_s, end_s,"
            " lang FROM sentences"
            " WHERE video_id = ? AND excluded = 0 ORDER BY idx", (video["id"],)
        )
    ]

    stats = Stats()
    rows: list[tuple] = []

    # Passthrough: a sentence already in the target language is copied verbatim.
    pending: list[dict] = []
    for s in sentences:
        key = cache_key(s["text"], lang.internal, gversion, PROMPT_VERSION, model)
        if s["lang"] == lang.internal or not is_translatable(s["text"]):
            rows.append((s["id"], lang.internal, s["text"], key, "passthrough",
                         PROMPT_VERSION, gversion, "ok", db.now()))
            stats.add(passthrough=1)
            continue
        hit = con.execute(
            "SELECT text FROM translation_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if hit:
            rows.append((s["id"], lang.internal, hit["text"], key, model,
                         PROMPT_VERSION, gversion, "ok", db.now()))
            stats.add(cached=1)
            continue
        pending.append(s)

    terms = _load_terms(con, lang.internal)
    batches = _batches(pending, settings.translate_batch_size,
                       settings.translate_context_sentences)
    results: dict[int, str] = {}
    results_lock = threading.Lock()

    def one_at_a_time(subset: list[dict], context: list[dict]) -> dict[int, str]:
        """Last resort: one sentence per request.

        Used both when a batch response will not parse and when specific ids
        come back missing. Slower per sentence, but a single sentence cannot
        drift against its own id.
        """
        got: dict[int, str] = {}
        for s in subset:
            stats.add(retried=1)
            try:
                sys_one, user_one = build_messages(lang, [s], context, terms)
                payload = client.json_chat(sys_one, user_one)
                accepted, missing, _ = validate_response(payload, [s], lang)
                got.update(accepted)
                if missing:
                    stats.add(failed=1)
            except DeepSeekError as exc:
                stats.add(failed=1)
                print(f"  [{lang.internal}] sentence {s['idx']} failed: "
                      f"{str(exc)[:120]}", file=sys.stderr)
        return got

    def run(job) -> None:
        batch, context = job
        system, user = build_messages(lang, batch, context, terms)
        try:
            payload = client.json_chat(system, user)
        except DeepSeekError as exc:
            # A malformed or truncated response tells us nothing about which
            # sentence broke it, so the batch is dissolved rather than dropped.
            print(f"  [{lang.internal}] batch unusable, retrying "
                  f"{len(batch)} sentence(s) individually: {str(exc)[:120]}",
                  file=sys.stderr)
            accepted = one_at_a_time(batch, context)
        else:
            accepted, missing, problems = validate_response(payload, batch, lang)
            if missing:
                # A missing id is exactly the case where positional matching
                # would corrupt the timeline, so it is re-asked, never inferred.
                accepted.update(
                    one_at_a_time([s for s in batch if s["idx"] in set(missing)], context)
                )
            if problems:
                print(f"  [{lang.internal}] {len(problems)} problem(s): {problems[:3]}",
                      file=sys.stderr)
        with results_lock:
            results.update(accepted)
        stats.add(translated=len(accepted))

    if batches:
        with ThreadPoolExecutor(max_workers=settings.max_in_flight) as pool:
            list(pool.map(run, batches))

    by_idx = {s["idx"]: s for s in pending}
    for idx, text in results.items():
        s = by_idx[idx]
        key = cache_key(s["text"], lang.internal, gversion, PROMPT_VERSION, model)
        rows.append((s["id"], lang.internal, text, key, model, PROMPT_VERSION,
                     gversion, "ok", db.now()))
        con.execute(
            "INSERT INTO translation_cache (cache_key, text, created_at)"
            " VALUES (?,?,?) ON CONFLICT(cache_key) DO NOTHING",
            (key, text, db.now()),
        )

    con.executemany(
        "INSERT INTO translations (sentence_id, lang, text, cache_key, model,"
        " prompt_version, glossary_version, status, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(sentence_id, lang) DO UPDATE SET"
        "   text = excluded.text, cache_key = excluded.cache_key,"
        "   model = excluded.model, prompt_version = excluded.prompt_version,"
        "   glossary_version = excluded.glossary_version, status = excluded.status,"
        "   created_at = excluded.created_at",
        rows,
    )
    return stats


_SHORTEN = """\
You shorten subtitle translations that do not fit on screen.

Target language: {prompt_name}
{register}

Each item gives the English source, your previous translation, and a hard
character limit. Produce a SHORTER translation that keeps the meaning and stays
within the limit. Drop filler and redundancy before you drop content. Never drop
a proper noun or a glossary term.

Reply with JSON: {{"translations": {{"<id>": "<shorter translation>"}}}}
"""


def repair_cps(con, talk, lang: Language, settings, client: DeepSeek) -> tuple[int, int]:
    """Second pass over cues that overflowed their reading-speed budget.

    S5 asks for brevity up front using the *source* length, but the targets
    expand by twenty per cent or more, so overflow is only visible once layout
    has run. This closes that loop with the measured limit rather than a guess.

    Returns (attempted, improved). A rewrite is kept only if it is actually
    shorter -- the model sometimes returns something longer, and accepting that
    would make the cue worse.
    """
    from pipeline.cue_layout import profile_for

    video = con.execute("SELECT id FROM videos WHERE slug = ?", (talk.slug,)).fetchone()
    rows = con.execute(
        "SELECT DISTINCT s.id, s.idx, s.asr_text, s.edited_text, s.corrected_text,"
        " s.start_s, s.end_s,"
        " s.lang src_lang, t.text FROM violations v"
        " JOIN cue_runs cr ON cr.id = v.cue_run_id"
        " JOIN sentences s ON s.id = v.sentence_id"
        " JOIN translations t ON t.sentence_id = s.id AND t.lang = cr.lang"
        " WHERE cr.video_id = ? AND cr.lang = ? AND v.kind = 'cps'"
        " ORDER BY s.idx",
        (video["id"], lang.internal),
    ).fetchall()
    # A passthrough sentence is the speaker's own words; shortening it would be
    # editing the transcript, not the translation.
    rows = [r for r in rows if r["src_lang"] != lang.internal]
    if not rows:
        return 0, 0

    profile = profile_for(lang.layout_code)
    gversion = current_version(con)
    model = f"{settings.translate_model}:{settings.translate_thinking}"
    system = _SHORTEN.format(prompt_name=lang.prompt_name, register=lang.register)

    improved = 0
    for i in range(0, len(rows), settings.translate_batch_size):
        chunk = rows[i:i + settings.translate_batch_size]
        parts = []
        budgets: dict[int, int] = {}
        for r in chunk:
            span = max(r["end_s"] - r["start_s"], 0.1)
            budget = max(int(span * profile.max_cps), 12)
            budgets[r["idx"]] = budget
            source = db.effective_text(r)
            parts.append(
                f'{r["idx"]}:\n  english: {source}\n  current: {r["text"]}\n'
                f'  limit: {budget} characters (currently {len(r["text"])})\n'
            )
        try:
            payload = client.json_chat(system, "".join(parts))
        except DeepSeekError as exc:
            print(f"  [{lang.internal}] shorten batch failed: {str(exc)[:120]}",
                  file=sys.stderr)
            continue
        got = payload.get("translations") or {}
        for r in chunk:
            new = str(got.get(str(r["idx"]), "")).strip()
            if not new or len(new) >= len(r["text"]):
                continue
            key = cache_key(db.effective_text(r), lang.internal,
                            gversion, PROMPT_VERSION, model)
            con.execute("UPDATE translations SET text = ? WHERE sentence_id = ? AND lang = ?",
                        (new, r["id"], lang.internal))
            con.execute(
                "INSERT INTO translation_cache (cache_key, text, created_at)"
                " VALUES (?,?,?) ON CONFLICT(cache_key) DO UPDATE SET text = excluded.text",
                (key, new, db.now()),
            )
            improved += 1
    return len(rows), improved


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="translate", description=__doc__)
    parser.add_argument("--slug")
    parser.add_argument("--lang", action="append",
                        help="target language; repeatable. Default: all thirteen")
    parser.add_argument("--model", help="override the configured model")
    parser.add_argument("--repair-cps", action="store_true",
                        help="second pass: shorten translations that overflowed "
                             "their reading-speed budget at S7. Run emit first.")
    args = parser.parse_args(argv)

    settings = load_settings()
    if args.model:
        settings = dataclasses.replace(settings, translate_model=args.model)
    con = db.connect(settings.db_path)
    langs = [lang_by_internal(c) for c in args.lang] if args.lang else list(ALL_LANGS)
    client = DeepSeek(model=settings.translate_model,
                      thinking=settings.translate_thinking)

    for talk in load_talks(slug=args.slug):
        for lang in langs:
            if args.repair_cps:
                tried, improved = repair_cps(con, talk, lang, settings, client)
                print(f"{talk.slug} [{lang.internal}] cps repair: {improved}/{tried} "
                      f"shortened")
                continue
            stats = translate_talk(con, talk, lang, settings, client)
            print(f"{talk.slug} [{lang.internal}] {stats.translated:,} translated, "
                  f"{stats.cached:,} cached, {stats.passthrough:,} passthrough, "
                  f"{stats.retried} retried, {stats.failed} failed")
    print(f"\n{client.usage}")
    con.close()
    return 0


def _looks_echoed(text: str, source: str, lang: Language) -> bool:
    """Did the model hand back the source instead of translating it?

    Byte-identical output in a different script is reliable evidence of that --
    with one exception. A source that is a single token is usually a proper
    noun ("Vox", "Syriza"), and those are routinely left in Latin script even
    in Chinese or Russian, so identity there is the correct answer rather than
    a failure. Requiring a space keeps the check on the case it was written
    for: a whole echoed sentence, which always has one.
    """
    if lang.internal not in NON_LATIN:
        return False
    if text != source:
        return False
    return " " in source.strip()

if __name__ == "__main__":
    raise SystemExit(main())
