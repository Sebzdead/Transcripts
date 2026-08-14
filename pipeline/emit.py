"""Stages S7 and S8 -- cue layout, then SRT files.

Layout is pure, offline and free, so the rules can be retuned and every track in
the archive rebuilt in seconds with zero API spend (I5). That is the whole
reason it is a separate stage from translation rather than folded into it.

Emit always writes every file and reports every violation, then exits non-zero
if any are errors. It must not refuse: with hundreds of files you want the whole
build plus a summary, and the cps second pass needs the violation list to exist
before it can retranslate anything.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

from pipeline import db
from pipeline.config import ALL_LANGS, Language, lang_by_internal, load_env, load_settings
from pipeline.cue_layout import Sentence as CueSentence
from pipeline.cue_layout import format_srt, layout_track, profile_for
from pipeline.ingest import load_talks

__all__ = ["LAYOUT_VERSION", "build_track", "write_srt"]

LAYOUT_VERSION = "2"   # 2: budoux phrase segmentation for unspaced scripts


def build_track(con, video_id: int, lang: Language):
    """Excluded sentences are dropped before layout, never after."""
    rows = con.execute(
        "SELECT s.id, s.idx, s.start_s, s.end_s, t.text, t.edited_text"
        " FROM sentences s JOIN translations t ON t.sentence_id = s.id"
        " WHERE s.video_id = ? AND t.lang = ? AND s.excluded = 0"
        " ORDER BY s.idx",
        (video_id, lang.internal),
    ).fetchall()
    sentences = []
    for row in rows:
        text = (row["edited_text"] or row["text"] or "").strip()
        if not text:
            continue
        # Carry the real sentence id through layout so every violation points
        # back at a row you can look up, rather than at a cue index.
        sentences.append(
            CueSentence(id=row["id"], text=text, start=row["start_s"], end=row["end_s"])
        )
    profile = profile_for(lang.layout_code)
    cues, violations = layout_track(sentences, profile)
    return cues, violations, profile


def write_srt(path: Path, cues) -> str:
    """UTF-8, no BOM, CRLF. Returns the sha256 of the bytes written."""
    body = format_srt(cues)
    data = body.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def emit_talk(con, talk, langs, settings) -> tuple[int, int]:
    video = con.execute(
        "SELECT id, title FROM videos WHERE slug = ?", (talk.slug,)
    ).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested")

    out_dir = settings.out_dir / talk.slug
    errors = warns = 0
    report: list[str] = [f"# {video['title']}", ""]
    report.append("| track | cues | errors | warnings | file |")
    report.append("|---|---|---|---|---|")

    for lang in langs:
        cues, violations, profile = build_track(con, video["id"], lang)
        if not cues:
            print(f"  {lang.internal:<4} no translations yet, skipped")
            continue

        # Filename uses the YouTube tag, not the internal code: the filename is
        # what a human checks against the upload dialogue.
        path = out_dir / f"{lang.yt_tag}.srt"
        digest = write_srt(path, cues)

        con.execute(
            "INSERT INTO cue_runs (video_id, lang, layout_version, profile_json,"
            " cue_count, srt_sha256, path, created_at) VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(video_id, lang) DO UPDATE SET"
            "   layout_version=excluded.layout_version, profile_json=excluded.profile_json,"
            "   cue_count=excluded.cue_count, srt_sha256=excluded.srt_sha256,"
            "   path=excluded.path, created_at=excluded.created_at",
            (video["id"], lang.internal, LAYOUT_VERSION,
             json.dumps(dataclasses.asdict(profile), ensure_ascii=False),
             len(cues), digest, str(path), db.now()),
        )
        # Always read the id back. On an UPSERT that takes the UPDATE branch,
        # lastrowid holds a stale rowid from an earlier insert -- truthy, wrong,
        # and it points `violations` at a cue_run that does not exist.
        run_id = con.execute(
            "SELECT id FROM cue_runs WHERE video_id=? AND lang=?",
            (video["id"], lang.internal),
        ).fetchone()["id"]

        con.execute("DELETE FROM violations WHERE cue_run_id = ?", (run_id,))
        rows = []
        for v in violations:
            rows.append((run_id, v.sentence_id, v.kind, v.severity, v.detail))
            if v.severity == "error":
                errors += 1
            else:
                warns += 1
        if rows:
            con.executemany(
                "INSERT INTO violations (cue_run_id, sentence_id, kind, severity, detail)"
                " VALUES (?,?,?,?,?)", rows,
            )

        n_err = sum(1 for r in rows if r[3] == "error")
        n_warn = len(rows) - n_err
        pct = (n_warn / len(cues) * 100) if cues else 0
        flag = "  <-- >2%" if pct > 2 else ""
        print(f"  {lang.internal:<4} {len(cues):>5} cues  "
              f"{n_err} error / {n_warn} warn ({pct:.1f}%){flag}  {path.name}")
        report.append(f"| {lang.internal} | {len(cues)} | {n_err} | {n_warn} "
                      f"| `{path.name}` |")

    misses = con.execute(
        "SELECT t.lang, count(*) c FROM translations t"
        " JOIN sentences s ON s.id = t.sentence_id"
        " WHERE s.video_id = ? AND t.status = 'glossary_miss' GROUP BY t.lang",
        (video["id"],),
    ).fetchall()
    if misses:
        report += ["", "## Glossary misses", ""]
        report += [f"- {r['lang']}: {r['c']}" for r in misses]

    excluded = con.execute(
        "SELECT idx, asr_text FROM sentences WHERE video_id = ? AND excluded = 1"
        " ORDER BY idx", (video["id"],)
    ).fetchall()
    if excluded:
        report += ["", "## Excluded sentences", ""]
        report += [f"- [{r['idx']:04d}] {r['asr_text']}" for r in excluded]

    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return errors, warns


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="emit", description=__doc__)
    parser.add_argument("--slug")
    parser.add_argument("--lang", action="append")
    args = parser.parse_args(argv)

    settings = load_settings()
    con = db.connect(settings.db_path)
    langs = [lang_by_internal(c) for c in args.lang] if args.lang else list(ALL_LANGS)

    total_err = total_warn = 0
    for talk in load_talks(slug=args.slug):
        print(f"{talk.slug}:")
        e, w = emit_talk(con, talk, langs, settings)
        total_err += e
        total_warn += w
    con.close()

    print(f"\n{total_err} error-severity violation(s), {total_warn} warning(s)")
    # Non-zero on errors so a script notices, but every file is written first.
    return 1 if total_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
