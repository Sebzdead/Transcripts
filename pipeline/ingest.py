"""Stage S0 -- Finished Cut in, 16 kHz mono FLAC and a `videos` row out.

The one rule worth more than the rest of this file: **only Finished Cuts may be
ingested.** A Session that is re-edited after transcription silently invalidates
every timestamp in fourteen languages and fails loudly nowhere. I1 catches it at
build time, but only if ingest runs again -- so the guard is here, at the front.

FLAC rather than WAV: lossless, roughly a third the size, and accepted by
Speechmatics. `audio_sha256` is computed over the FLAC, never the source video:
re-exporting with different container metadata must not invalidate a transcript,
but re-editing the audio must.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pipeline import db
from pipeline.config import load_env, load_settings

__all__ = ["Talk", "load_talks", "extract_audio", "sha256_file", "probe_duration"]

CHUNK = 1 << 20


@dataclass(frozen=True)
class Talk:
    slug: str
    title: str
    source: Path
    leadoff: Path | None


def load_talks(path: Path | str = "talks.toml", slug: str | None = None) -> list[Talk]:
    """Slugs are explicit here, never derived from filenames.

    `building_the_rci.mp4` (the Session) and `Build The RCI.mp4` (its Finished
    Cut) are the same talk, and no rule maps between those names.
    """
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    talks = [
        Talk(
            slug=t["slug"],
            title=t["title"],
            source=Path(t["source"]),
            leadoff=Path(t["leadoff"]) if t.get("leadoff") else None,
        )
        for t in raw["talk"]
    ]
    if slug:
        talks = [t for t in talks if t.slug == slug]
        if not talks:
            raise SystemExit(f"no talk with slug {slug!r} in {path}")
    return talks


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #


def extract_audio(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error",
            "-i", str(source),
            # -sample_fmt s16 is not optional. Decoding AAC yields floats, and
            # without this FLAC encodes 24-bit: the bottom 8 bits are decode
            # noise, incompressible, and the "compressed" file comes out larger
            # than the 16-bit source. 16-bit is also what Speechmatics wants.
            "-vn", "-ac", "1", "-ar", "16000",
            "-sample_fmt", "s16", "-c:a", "flac", "-compression_level", "8",
            "-y", str(dest),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {source.name}:\n{result.stderr.strip()}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


# --------------------------------------------------------------------------- #
# Ingest
# --------------------------------------------------------------------------- #


def check_is_finished(source: Path, finished_dir: Path, *, allow_unfinished: bool) -> None:
    resolved = source.resolve()
    finished = finished_dir.resolve()
    if resolved.is_relative_to(finished):
        return
    if allow_unfinished:
        print(f"  WARNING: {source} is not under {finished_dir}. Ingesting anyway "
              f"because --allow-unfinished was given. If this file is re-edited "
              f"later, every timestamp in all fourteen tracks becomes wrong.",
              file=sys.stderr)
        return
    raise SystemExit(
        f"refusing to ingest {source}\n"
        f"  it is not under {finished_dir}, so it may not be a Finished Cut.\n"
        f"  Re-editing after transcription invalidates every timestamp in all\n"
        f"  fourteen languages, silently. Pass --allow-unfinished only if you\n"
        f"  are certain this audio is final."
    )


def _staleness(talk: Talk, dest: Path, existing) -> str | None:
    """Why the extracted FLAC no longer represents the source, or None."""
    if existing["source_path"] != str(talk.source):
        return f"source moved to {talk.source}"
    if talk.source.stat().st_mtime > dest.stat().st_mtime:
        return "source is newer than the extracted audio"
    return None


def ingest(con, talk: Talk, settings, *, allow_unfinished: bool, force: bool) -> bool:
    """Returns True if work was done, False if this was a no-op."""
    if not talk.source.exists():
        raise SystemExit(f"{talk.slug}: source not found at {talk.source}")
    check_is_finished(talk.source, settings.finished_dir, allow_unfinished=allow_unfinished)

    dest = settings.work_dir / f"{talk.slug}.flac"
    existing = con.execute(
        "SELECT id, audio_sha256, audio_path, source_path FROM videos WHERE slug = ?",
        (talk.slug,)
    ).fetchone()

    if dest.exists() and existing and not force:
        # The skip must be justified against the SOURCE, not against our own
        # output. Comparing the FLAC to the database only proves the FLAC has
        # not rotted -- it says nothing about whether the Finished Cut was
        # re-edited since, and a re-cut source that silently fails to ingest is
        # worse than one that fails loudly: I1 never fires, so every timestamp
        # in fourteen tracks ends up describing a video that no longer exists.
        stale = _staleness(talk, dest, existing)
        if stale:
            print(f"{talk.slug}: {stale}; re-extracting")
        else:
            digest = sha256_file(dest)
            if digest == existing["audio_sha256"]:
                print(f"{talk.slug}: already ingested ({digest[:12]}), nothing to do")
                return False
            print(f"{talk.slug}: FLAC on disk does not match the database "
                  f"({digest[:12]} vs {existing['audio_sha256'][:12]}); re-extracting")

    print(f"{talk.slug}: extracting audio from {talk.source.name}")
    extract_audio(talk.source, dest)
    digest = sha256_file(dest)
    duration = probe_duration(dest)
    size_mb = dest.stat().st_size / (1 << 20)
    print(f"  {dest.name}  {duration/60:.1f} min  {size_mb:.0f} MB  sha {digest[:12]}")

    if existing and existing["audio_sha256"] != digest:
        print(f"  WARNING: audio_sha256 changed for an already-ingested talk. Any "
              f"transcript for it is now invalid (I1) and must be regenerated.",
              file=sys.stderr)

    con.execute(
        "INSERT INTO videos (slug, title, source_path, audio_path, audio_sha256,"
        " duration_s, leadoff_path, created_at) VALUES (?,?,?,?,?,?,?,?)"
        " ON CONFLICT(slug) DO UPDATE SET"
        "   title = excluded.title, source_path = excluded.source_path,"
        "   audio_path = excluded.audio_path, audio_sha256 = excluded.audio_sha256,"
        "   duration_s = excluded.duration_s, leadoff_path = excluded.leadoff_path",
        (talk.slug, talk.title, str(talk.source), str(dest), digest, duration,
         str(talk.leadoff) if talk.leadoff else None, db.now()),
    )
    return True


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="ingest", description=__doc__)
    parser.add_argument("--slug", help="one talk; default every talk in talks.toml")
    parser.add_argument("--allow-unfinished", action="store_true",
                        help="ingest a source outside Finished/ (see the warning)")
    parser.add_argument("--force", action="store_true", help="re-extract even if unchanged")
    args = parser.parse_args(argv)

    settings = load_settings()
    con = db.connect(settings.db_path)
    done = 0
    for talk in load_talks(slug=args.slug):
        if ingest(con, talk, settings,
                  allow_unfinished=args.allow_unfinished, force=args.force):
            done += 1
    con.close()
    print(f"\ningested {done} talk(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
