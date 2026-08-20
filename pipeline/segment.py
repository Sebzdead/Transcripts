"""Stage S2 -- words into sentences.

Reads the stored ASR JSON, never a live response. Produces strictly ordered,
non-overlapping sentences (I3) whose spans come straight from word timings.

**No padding.** Cue layout owns every timing adjustment; if S2 pads spans, cues
drift out of sync with speech and the cause is invisible three stages later.
Clamping an obviously-broken word duration is a different thing -- that is
repairing an ASR artefact, not making a layout decision, and it is called out
where it happens.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from pipeline import db
from pipeline.asr import config_hash, current_config
from pipeline.config import load_env, load_settings
from pipeline.ingest import load_talks

__all__ = ["Word", "Sentence", "parse_words", "build_sentences", "smooth_languages"]

# Melia occasionally stretches a word's end_time across the silence that follows
# it -- the pilot has one "Okay" spanning 12.9 seconds. Left alone that becomes a
# cue parked on screen for thirteen seconds. Speech rarely exceeds this.
MAX_WORD_S = 2.0

# A language label only flips the sentence when it persists. Diarization smears
# at turn boundaries, so a lone Spanish word inside an English run is noise, not
# a switch, and honouring it would produce one-word sentences.
MIN_LANG_RUN = 3


@dataclass
class Word:
    idx: int
    text: str
    start_s: float
    end_s: float
    confidence: float | None
    speaker: str | None
    language: str | None
    is_punct: bool
    is_eos: bool
    attaches_to: str


@dataclass
class Sentence:
    idx: int
    text: str
    start_s: float
    end_s: float
    speaker: str | None
    lang: str
    mean_conf: float | None
    word_count: int


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def parse_words(payload: dict) -> list[Word]:
    """Flatten json-v2 results into an ordered word list.

    Punctuation is kept as its own entry -- it carries `is_eos`, which is the
    primary sentence boundary signal, and `attaches_to`, which is how the text
    is reassembled without spaces before commas.
    """
    words: list[Word] = []
    for item in payload.get("results", []):
        kind = item.get("type")
        if kind not in ("word", "punctuation"):
            continue  # new item types may appear; ignoring them is documented
        alt = (item.get("alternatives") or [{}])[0]
        end = float(item.get("end_time", 0.0))
        start = float(item.get("start_time", 0.0))
        if kind == "word" and end - start > MAX_WORD_S:
            end = start + MAX_WORD_S
        words.append(
            Word(
                idx=len(words),
                text=alt.get("content", ""),
                start_s=start,
                end_s=max(end, start),
                confidence=alt.get("confidence"),
                speaker=alt.get("speaker"),
                language=alt.get("language"),
                is_punct=kind == "punctuation",
                is_eos=bool(item.get("is_eos")),
                attaches_to=item.get("attaches_to", "previous"),
            )
        )
    return words


def smooth_languages(words: list[Word], min_run: int = MIN_LANG_RUN) -> None:
    """Relabel language runs too short to be a real switch, in place.

    Punctuation inherits from its neighbours rather than voting, since its label
    is incidental.
    """
    spoken = [w for w in words if not w.is_punct]
    if not spoken:
        return
    runs: list[list[Word]] = [[spoken[0]]]
    for w in spoken[1:]:
        if w.language == runs[-1][-1].language:
            runs[-1].append(w)
        else:
            runs.append([w])
    for i, run in enumerate(runs):
        if len(run) >= min_run:
            continue
        before = runs[i - 1][-1].language if i > 0 else None
        after = runs[i + 1][0].language if i + 1 < len(runs) else None
        # Only absorb a short run when it is genuinely surrounded, so a real
        # switch at the very start or end of a talk is not erased.
        if before is not None and before == after:
            for w in run:
                w.language = before


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #


def _render(chunk: list[Word]) -> str:
    parts: list[str] = []
    for w in chunk:
        if w.is_punct and w.attaches_to == "previous" and parts:
            parts[-1] = parts[-1] + w.text
        else:
            parts.append(w.text)
    return " ".join(parts).strip()


def _finish(chunk: list[Word], idx: int) -> Sentence | None:
    spoken = [w for w in chunk if not w.is_punct]
    if not spoken:
        return None
    confs = [w.confidence for w in spoken if w.confidence is not None]
    langs: dict[str, int] = {}
    for w in spoken:
        langs[w.language or "en"] = langs.get(w.language or "en", 0) + 1
    return Sentence(
        idx=idx,
        text=_render(chunk),
        start_s=spoken[0].start_s,
        end_s=max(w.end_s for w in spoken),
        speaker=spoken[0].speaker,
        lang=max(langs, key=lambda k: langs[k]),
        mean_conf=sum(confs) / len(confs) if confs else None,
        word_count=len(spoken),
    )


def build_sentences(
    words: list[Word], *, max_span_s: float = 20.0, min_span_s: float = 0.3
) -> list[Sentence]:
    chunks: list[list[Word]] = []
    current: list[Word] = []
    last: Word | None = None

    for w in words:
        if not w.is_punct and last is not None:
            # A speaker change or a settled language change always ends a
            # sentence, whatever the punctuation says.
            if w.speaker != last.speaker or w.language != last.language:
                if current:
                    chunks.append(current)
                    current = []
        current.append(w)
        if not w.is_punct:
            last = w
        if w.is_punct and w.is_eos:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)

    chunks = _split_long(chunks, max_span_s)
    sentences = [s for s in (_finish(c, 0) for c in chunks) if s is not None]
    sentences = _merge_short(sentences, min_span_s)
    for i, s in enumerate(sentences):
        s.idx = i
    _assert_ordered(sentences)
    return sentences


def _split_long(chunks: list[list[Word]], max_span_s: float) -> list[list[Word]]:
    """Split anything over the cap at its longest internal pause.

    Unbroken speech over twenty seconds produces pathological cue counts
    downstream, and the longest pause is the least-bad place to cut.
    """
    out: list[list[Word]] = []
    queue = list(chunks)
    while queue:
        chunk = queue.pop(0)
        spoken = [w for w in chunk if not w.is_punct]
        if len(spoken) < 4 or spoken[-1].end_s - spoken[0].start_s <= max_span_s:
            out.append(chunk)
            continue
        best_gap, best_at = -1.0, None
        for i in range(1, len(spoken) - 1):
            gap = spoken[i].start_s - spoken[i - 1].end_s
            if gap > best_gap:
                best_gap, best_at = gap, spoken[i]
        if best_at is None:
            out.append(chunk)
            continue
        cut = chunk.index(best_at)
        left, right = chunk[:cut], chunk[cut:]
        if not left or not right:
            out.append(chunk)
            continue
        out.append(left)
        queue.insert(0, right)
    return out


# A sentence whose words all share one timestamp has no duration at all and can
# never become a cue. Melia emits these as fragments at speaker boundaries
# ("during", a repeated half-line). They are excluded rather than deleted, so
# they show up in the report instead of vanishing.
ZERO_SPAN_S = 0.05


def _merge_short(sentences: list[Sentence], min_span_s: float) -> list[Sentence]:
    """Fold sub-threshold sentences into the next one, when compatible."""
    out: list[Sentence] = []
    pending: Sentence | None = None
    for s in sentences:
        if pending is not None:
            if pending.speaker == s.speaker and pending.lang == s.lang:
                s = Sentence(
                    idx=pending.idx,
                    text=f"{pending.text} {s.text}".strip(),
                    start_s=pending.start_s,
                    end_s=s.end_s,
                    speaker=s.speaker,
                    lang=s.lang,
                    mean_conf=s.mean_conf,
                    word_count=pending.word_count + s.word_count,
                )
            else:
                out.append(pending)
            pending = None
        if s.end_s - s.start_s < min_span_s:
            pending = s
            continue
        out.append(s)
    if pending is not None:
        out.append(pending)
    return out


def _assert_ordered(sentences: list[Sentence]) -> None:
    """I3. Do not trust the ASR -- assert it."""
    for a, b in zip(sentences, sentences[1:]):
        if b.start_s < a.end_s - 1e-6:
            raise AssertionError(
                f"I3 violated: sentence {b.idx} starts at {b.start_s:.3f} before "
                f"sentence {a.idx} ends at {a.end_s:.3f}"
            )
        if b.start_s < a.start_s:
            raise AssertionError(f"I3 violated: sentence {b.idx} precedes {a.idx}")


# --------------------------------------------------------------------------- #
# Stage
# --------------------------------------------------------------------------- #


def segment(con, talk, settings, *, low_conf: float, force: bool = False) -> int:
    video = con.execute(
        "SELECT id, audio_sha256 FROM videos WHERE slug = ?", (talk.slug,)
    ).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested")
    # Resolve the authoritative transcript by CONFIG, not by recency. The pilot
    # has several stored transcripts from the M2 comparison, and taking the most
    # recent would let a diagnostic run become the source of truth for fourteen
    # tracks without anything saying so.
    digest = config_hash(current_config(settings, con))
    job = con.execute(
        "SELECT raw_path FROM asr_jobs WHERE video_id = ? AND audio_sha256 = ?"
        " AND config_hash = ? AND status = 'done' ORDER BY completed_at DESC LIMIT 1",
        (video["id"], video["audio_sha256"], digest),
    ).fetchone()
    if not job or not job["raw_path"] or not Path(job["raw_path"]).exists():
        others = con.execute(
            "SELECT config_hash FROM asr_jobs WHERE video_id = ? AND status = 'done'",
            (video["id"],),
        ).fetchall()
        detail = (
            f" Stored transcripts exist under other configs "
            f"({', '.join(r['config_hash'][:8] for r in others)}), but they were "
            f"produced by a different ASR configuration and are not interchangeable."
            if others else ""
        )
        raise SystemExit(
            f"{talk.slug}: no transcript for the current ASR config "
            f"({digest[:8]}).{detail} Run S1."
        )

    payload = json.loads(Path(job["raw_path"]).read_text(encoding="utf-8"))
    words = parse_words(payload)
    smooth_languages(words)
    sentences = build_sentences(
        words,
        max_span_s=settings.max_span_s,
        min_span_s=settings.min_span_s,
    )

    # Re-segmenting rebuilds every sentence row, which throws away your edits and
    # any exclusions you made. Refuse rather than discard them silently.
    edits = con.execute(
        "SELECT count(*) FROM sentences WHERE video_id = ?"
        " AND (edited_text IS NOT NULL OR (excluded = 1 AND flag IS NOT 'zero_span'))",
        (video["id"],),
    ).fetchone()[0]
    if edits and not force:
        raise SystemExit(
            f"{talk.slug}: refusing to re-segment -- {edits} sentence(s) carry your\n"
            f"  edits or exclusions, and rebuilding would discard them. Re-export and\n"
            f"  re-approve afterwards if you mean it, then pass --force."
        )

    # Sentence ids are about to change, so everything keyed on them goes too.
    # This is cheap to rebuild: translation_cache is keyed on source TEXT, not on
    # sentence id, so re-translating costs nothing but a few seconds.
    con.execute(
        "DELETE FROM violations WHERE cue_run_id IN"
        " (SELECT id FROM cue_runs WHERE video_id = ?)", (video["id"],)
    )
    con.execute("DELETE FROM cue_runs WHERE video_id = ?", (video["id"],))
    con.execute(
        "DELETE FROM translations WHERE sentence_id IN"
        " (SELECT id FROM sentences WHERE video_id = ?)", (video["id"],)
    )
    con.execute("DELETE FROM sentences WHERE video_id = ?", (video["id"],))
    con.execute("DELETE FROM words WHERE video_id = ?", (video["id"],))
    # The approval was of a transcript that no longer exists. I2 means "a human
    # read THIS text", and S5 only checks that approved_at is non-NULL -- so
    # leaving it set here would let translation spend on sentences nobody has
    # seen, which is exactly the thing the gate exists to prevent.
    con.execute(
        "UPDATE videos SET approved_at = NULL, status = 'segmented' WHERE id = ?",
        (video["id"],),
    )
    con.executemany(
        "INSERT INTO words (video_id, idx, text, start_s, end_s, confidence,"
        " speaker, language, is_punct) VALUES (?,?,?,?,?,?,?,?,?)",
        [(video["id"], w.idx, w.text, w.start_s, w.end_s, w.confidence,
          w.speaker, w.language, int(w.is_punct)) for w in words],
    )
    con.executemany(
        "INSERT INTO sentences (video_id, idx, asr_text, start_s, end_s, speaker,"
        " lang, mean_conf, flag, excluded) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(video["id"], s.idx, s.text, s.start_s, s.end_s, s.speaker, s.lang,
          s.mean_conf,
          "zero_span" if s.end_s - s.start_s < ZERO_SPAN_S
          else ("low_conf" if s.mean_conf is not None and s.mean_conf < low_conf
                else None),
          1 if s.end_s - s.start_s < ZERO_SPAN_S else 0)
         for s in sentences],
    )

    by_lang: dict[str, float] = {}
    for s in sentences:
        by_lang[s.lang] = by_lang.get(s.lang, 0.0) + (s.end_s - s.start_s)
    spoken = [w for w in words if not w.is_punct]
    print(f"{talk.slug}: {len(spoken):,} words -> {len(sentences):,} sentences")
    print(f"  speakers: {len({w.speaker for w in spoken})}")
    for lang, secs in sorted(by_lang.items(), key=lambda kv: -kv[1]):
        n = sum(1 for s in sentences if s.lang == lang)
        print(f"  {lang}: {n:,} sentences, {secs/60:.1f} min")
    flagged = sum(1 for s in sentences
                  if s.mean_conf is not None and s.mean_conf < low_conf)
    print(f"  low confidence (<{low_conf}): {flagged:,}")
    return len(sentences)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="segment", description=__doc__)
    parser.add_argument("--slug")
    parser.add_argument("--force", action="store_true",
                        help="re-segment even if it discards your edits")
    args = parser.parse_args(argv)
    settings = load_settings()
    con = db.connect(settings.db_path)
    for talk in load_talks(slug=args.slug):
        segment(con, talk, settings, low_conf=settings.low_conf_threshold,
                force=args.force)
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
