"""Stage S3 -- export the transcript for you to read and edit.

This file is the only place a human touches the archive, and everything
downstream inherits whatever it gets wrong. It therefore has to survive a round
trip that carries timing back: plain prose cannot, because once edited nothing
maps text to word timestamps, and every cue in fourteen languages depends on
them.

Hence the prefix. Each line carries its sentence id, start time, speaker and
language ahead of a `|` delimiter. Edit anything after the delimiter; never
touch what comes before it. The id is the anchor that makes re-import safe (I11).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pipeline import db
from pipeline.config import load_env, load_settings
from pipeline.ingest import load_talks

__all__ = ["Line", "format_line", "parse_line", "PREFIX_RE", "export"]

# [0041] 1:07:40 S8 es | Hay stalinistas que dicen
PREFIX_RE = re.compile(
    r"^\[(?P<idx>\d+)\]\s+"
    r"(?P<time>\d+:\d{2}:\d{2})\s+"
    r"(?P<speaker>\S+)\s+"
    r"(?P<lang>[a-z]{2,3})\s*\|\s?"
    r"(?P<text>.*)$"
)

HEADER = """\
# {title}

{stats}

## How to edit this file

- **Edit only what follows the `|`.** Everything before it is the anchor that
  puts your correction back on the right timestamp.
- **Delete a whole line** to drop that sentence from translation. The row and
  its timing are kept, so it stays auditable and can be brought back.
- **Do not split or merge lines.** Both need invented timing, and invented
  timing has no correctness check. Rewrite in place instead -- cue layout does
  the line-breaking, so long lines are fine.
- Run `python -m pipeline.transcript approve {slug}` when you are done.

Lines marked `es` are Spanish. See `transcript.review.md`.

---

"""


@dataclass(frozen=True)
class Line:
    idx: int
    start_s: float
    speaker: str
    lang: str
    text: str


def _hms(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600}:{total // 60 % 60:02d}:{total % 60:02d}"


def format_line(idx: int, start_s: float, speaker: str | None, lang: str, text: str) -> str:
    return f"[{idx:04d}] {_hms(start_s)} {speaker or '--'} {lang} | {text}"


def parse_line(line: str) -> Line | None:
    """Parse one transcript line. Returns None for anything that is not one."""
    match = PREFIX_RE.match(line.rstrip("\n"))
    if not match:
        return None
    h, m, s = (int(p) for p in match["time"].split(":"))
    return Line(
        idx=int(match["idx"]),
        start_s=float(h * 3600 + m * 60 + s),
        speaker=match["speaker"],
        lang=match["lang"],
        text=match["text"].strip(),
    )


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


def _spanish_runs(rows) -> list[list]:
    """Group consecutive Spanish sentences into contiguous runs."""
    runs: list[list] = []
    for row in rows:
        if row["lang"] == "en":
            continue
        if runs and row["idx"] == runs[-1][-1]["idx"] + 1:
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def _review_report(rows: list) -> str:
    """Check the claim the whole design now rests on.

    Dropping Spanish is safe only while every Spanish passage is followed by its
    English rendering. That holds for the pilot, but nothing in the pipeline
    enforces it, and a talk where someone speaks Spanish *without* an
    interpreter would lose real content with no error anywhere. So it is checked
    per talk and reported here rather than assumed.
    """
    by_idx = {r["idx"]: r for r in rows}
    runs = _spanish_runs(rows)
    if not runs:
        return "# Spanish review\n\nNo Spanish in this talk.\n"

    out = ["# Spanish review", ""]
    total = sum(r["end_s"] - r["start_s"] for run in runs for r in run)
    out.append(f"{len(runs)} Spanish passage(s), {total/60:.1f} min total.")
    out.append("")
    out.append(
        "Each passage below is shown with the English that follows it. If a "
        "passage has **no** English rendering after it, that content exists only "
        "in Spanish and would be lost if the Spanish were dropped."
    )
    out.append("")

    unrendered = []
    for run in runs:
        first, last = run[0], run[-1]
        following = [by_idx[i] for i in range(last["idx"] + 1, last["idx"] + 4)
                     if i in by_idx]
        english = [r for r in following if r["lang"] == "en"]
        status = "followed by English" if english else "**NO ENGLISH FOLLOWS**"
        if not english:
            unrendered.append(first)
        out.append(f"## {_hms(first['start_s'])} — {len(run)} sentence(s), "
                   f"speaker {first['speaker']} — {status}")
        out.append("")
        for r in run:
            out.append(f"    [{r['idx']:04d}] es  {db.effective_text(r)}")
        for r in english[:2]:
            out.append(f"    [{r['idx']:04d}] en  {db.effective_text(r)}")
        out.append("")

    if unrendered:
        out.insert(2, f"> **{len(unrendered)} passage(s) have no English rendering.** "
                      f"Dropping those would lose content.\n")
    return "\n".join(out) + "\n"


def export(con, talk, settings) -> Path:
    video = con.execute(
        "SELECT id, title, approved_at FROM videos WHERE slug = ?", (talk.slug,)
    ).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested")
    rows = con.execute(
        "SELECT idx, asr_text, edited_text, corrected_text, start_s, end_s,"
        " speaker, lang, flag,"
        " excluded FROM sentences WHERE video_id = ? ORDER BY idx", (video["id"],)
    ).fetchall()
    if not rows:
        raise SystemExit(f"{talk.slug}: no sentences. Run S2 first.")

    out_dir = settings.out_dir / talk.slug
    out_dir.mkdir(parents=True, exist_ok=True)

    by_lang: dict[str, int] = {}
    for r in rows:
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
    duration = rows[-1]["end_s"]
    stats = (
        f"{len(rows):,} sentences | {duration/60:.0f} min | "
        + ", ".join(f"{n:,} {lang}" for lang, n in sorted(by_lang.items(), key=lambda kv: -kv[1]))
        + f" | {len({r['speaker'] for r in rows})} speakers"
    )

    lines = [HEADER.format(title=video["title"], stats=stats, slug=talk.slug)]
    for r in rows:
        if r["excluded"]:
            continue
        text = db.effective_text(r)
        lines.append(format_line(r["idx"], r["start_s"], r["speaker"], r["lang"], text))

    path = out_dir / "transcript.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    review = out_dir / "transcript.review.md"
    review.write_text(_review_report(list(rows)), encoding="utf-8")

    print(f"{talk.slug}: {path}  ({len(rows):,} sentences)")
    print(f"{talk.slug}: {review}")
    if video["approved_at"]:
        print(f"  NOTE: this talk was approved at {video['approved_at']}. Re-exporting "
              f"does not un-approve it, but edits made now need `approve` again.")
    return path


# --------------------------------------------------------------------------- #
# Import (S4) -- the other half of the round trip
# --------------------------------------------------------------------------- #


@dataclass
class ImportResult:
    edited: int
    excluded: int
    restored: int
    unchanged: int

    @property
    def changed(self) -> int:
        return self.edited + self.excluded + self.restored


class TranscriptError(SystemExit):
    """Raised with a message naming the offending line, always by line number."""


def read_transcript(path: Path) -> tuple[dict[int, Line], list[str]]:
    """Parse an edited transcript. Returns (lines by id, problems).

    Problems are collected rather than raised one at a time, so a file with
    several mistakes reports all of them in one pass instead of making you fix
    them one run at a time.
    """
    by_idx: dict[int, Line] = {}
    seen_at: dict[int, int] = {}
    problems: list[str] = []
    started = False

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parsed = parse_line(raw)
        if parsed is None:
            # Prose above the first sentence is the instruction header. Prose
            # *below* it is either a split gone wrong or a corrupted line, and
            # silently ignoring it would lose whatever you typed there.
            if started and raw.strip():
                problems.append(
                    f"line {lineno}: not a transcript line, and it appears below the "
                    f"transcript body. If you split a sentence, undo it -- splitting "
                    f"needs invented timing. Rewrite in place instead.\n"
                    f"    {raw.strip()[:100]}"
                )
            continue
        started = True
        if parsed.idx in by_idx:
            problems.append(
                f"line {lineno}: sentence [{parsed.idx:04d}] already appeared on line "
                f"{seen_at[parsed.idx]}. Duplicating a prefix is how a split shows up, "
                f"and there is no way to time the two halves. Rewrite in place instead."
            )
            continue
        by_idx[parsed.idx] = parsed
        seen_at[parsed.idx] = lineno
    return by_idx, problems


def import_transcript(con, talk, settings, *, dry_run: bool = False) -> ImportResult:
    video = con.execute(
        "SELECT id FROM videos WHERE slug = ?", (talk.slug,)
    ).fetchone()
    if not video:
        raise TranscriptError(f"{talk.slug}: not ingested")
    path = settings.out_dir / talk.slug / "transcript.md"
    if not path.exists():
        raise TranscriptError(f"{talk.slug}: {path} not found. Run `export` first.")

    rows = {
        r["idx"]: r
        for r in con.execute(
            "SELECT idx, asr_text, edited_text, corrected_text, excluded, flag"
            " FROM sentences"
            " WHERE video_id = ? ORDER BY idx", (video["id"],)
        )
    }
    by_idx, problems = read_transcript(path)

    unknown = sorted(set(by_idx) - set(rows))
    if unknown:
        problems.append(
            f"{len(unknown)} sentence id(s) are not in this talk: "
            f"{', '.join(f'[{i:04d}]' for i in unknown[:8])}"
            f"{' ...' if len(unknown) > 8 else ''}. An id is the anchor to a "
            f"timestamp; one that does not exist cannot be placed."
        )
    if problems:
        raise TranscriptError(
            f"{talk.slug}: refusing to import -- {len(problems)} problem(s):\n\n  "
            + "\n\n  ".join(problems)
        )

    result = ImportResult(0, 0, 0, 0)
    updates: list[tuple] = []
    for idx, row in rows.items():
        current = db.effective_text(row)
        line = by_idx.get(idx)

        if line is None:
            if not row["excluded"]:
                result.excluded += 1
                updates.append((row["edited_text"], 1, idx))
            continue

        # A zero-span sentence has no duration and can never become a cue, so
        # its exclusion is structural, not editorial. A stale transcript listing
        # it must not bring it back.
        if row["flag"] == "zero_span":
            if not row["excluded"]:
                updates.append((row["edited_text"], 1, idx))
                result.excluded += 1
            continue

        if row["excluded"]:
            result.restored += 1

        if line.text != current:
            result.edited += 1
            # An edit that merely restores the ASR text clears the override
            # rather than storing a redundant copy, so cache keys stay stable.
            # The baseline is the corrected text, not the raw ASR: accepting a
            # machine correction must not be recorded as a human edit, or every
            # corrected sentence would look hand-touched forever.
            baseline = row["corrected_text"] or row["asr_text"]
            new_edit = None if line.text == baseline else line.text
            updates.append((new_edit, 0, idx))
        elif row["excluded"]:
            updates.append((row["edited_text"], 0, idx))
        else:
            result.unchanged += 1

    if not dry_run and updates:
        con.executemany(
            "UPDATE sentences SET edited_text = ?, excluded = ?"
            " WHERE video_id = ? AND idx = ?",
            [(a, b, video["id"], c) for a, b, c in updates],
        )
    return result


def cmd_import(args, con, settings) -> None:
    for talk in load_talks(slug=args.slug):
        r = import_transcript(con, talk, settings, dry_run=args.dry_run)
        prefix = "would apply" if args.dry_run else "applied"
        print(f"{talk.slug}: {prefix} -- {r.edited} edited, {r.excluded} excluded, "
              f"{r.restored} restored, {r.unchanged} unchanged")


def cmd_approve(args, con, settings) -> None:
    for talk in load_talks(slug=args.slug):
        r = import_transcript(con, talk, settings, dry_run=args.dry_run)
        print(f"{talk.slug}: {r.edited} edited, {r.excluded} excluded, "
              f"{r.restored} restored, {r.unchanged} unchanged")
        if args.dry_run:
            print("  dry run -- nothing written, not approved")
            continue
        con.execute(
            "UPDATE videos SET approved_at = ?, status = 'approved' WHERE slug = ?",
            (db.now(), talk.slug),
        )
        export(con, talk, settings)
        print(f"  approved. S5 may now spend on this talk.")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="transcript", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("export", help="write transcript.md for review")
    exp.add_argument("--slug")
    exp.set_defaults(func=lambda a, c, s: [export(c, t, s) for t in load_talks(slug=a.slug)])

    imp = sub.add_parser("import", help="apply your edits without approving")
    imp.add_argument("--slug")
    imp.add_argument("--dry-run", action="store_true")
    imp.set_defaults(func=cmd_import)

    app = sub.add_parser("approve", help="apply edits, approve the talk, unblock S5")
    app.add_argument("--slug")
    app.add_argument("--dry-run", action="store_true")
    app.set_defaults(func=cmd_approve)

    args = parser.parse_args(argv)
    settings = load_settings()
    con = db.connect(settings.db_path)
    try:
        args.func(args, con, settings)
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
