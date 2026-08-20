"""Stage S1 -- Speechmatics batch transcription.

Submit, poll, fetch, store. The stored file is the source of truth for every
downstream stage; nothing parses a live response.

Two operational facts learned the hard way, both encoded here:

* **Job results expire.** A job that completed four days ago is gone -- not just
  its audio, the whole record. So the transcript is fetched and written to disk
  in the same run that polls for it, and never re-fetched.
* **`additional_vocab` is a submission parameter.** Changing the glossary means
  transcribing again, which is why Gate 1 stands in front of this stage.

Raw responses are keyed by config hash (`raw/asr/<slug>.<hash>.json`), so
re-transcribing under a different configuration writes a new file and can never
overwrite an existing one (I10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from pipeline import db
from pipeline.config import load_env, load_settings
from pipeline.glossary import additional_vocab
from pipeline.ingest import load_talks

__all__ = ["Speechmatics", "build_config", "config_hash", "raw_path_for"]

BASE_URL = "https://asr.api.speechmatics.com/v2"
TERMINAL = frozenset({"done", "rejected"})


class SpeechmaticsError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def build_config(
    settings,
    vocab: list[dict[str, object]],
    *,
    language: str | None = None,
    domain: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """The transcription_config sent to Speechmatics.

    Two families with incompatible feature sets:

    * **Enhanced** (`language: en`, optionally a bilingual `domain`) takes
      `additional_vocab` and `punctuation_overrides`, and reports one language
      for the whole job -- the pack's name, not a detection.
    * **Melia 1** (`model: melia-1`, `language: multi`) labels language *per
      word*, and rejects both `additional_vocab` and `punctuation_overrides`
      outright with an HTTP 400.

    Choosing Melia therefore means the glossary never reaches ASR. That is a
    real cost, not a detail, so it is refused loudly here rather than discovered
    as a rejected job.
    """
    resolved_model = model if model is not None else getattr(settings, "asr_model", None)

    if resolved_model == "melia-1":
        if vocab:
            raise SystemExit(
                "melia-1 does not accept additional_vocab: the glossary cannot reach\n"
                "  ASR under this model, so its sounds_like entries buy nothing.\n"
                "  Either switch to language='en' (glossary works, no per-word\n"
                "  language labels) or pass --no-vocab to accept that trade."
            )
        return {
            "type": "transcription",
            "transcription_config": {
                "model": "melia-1",
                "language": "multi",
                "language_hints": ["en", "es"],
                "diarization": "speaker",
            },
        }

    transcription: dict[str, Any] = {
        "language": language if language is not None else settings.asr_language,
        "operating_point": settings.asr_operating_point,
        "diarization": "speaker",
        "punctuation_overrides": {"sensitivity": 0.5},
    }
    resolved_domain = domain if domain is not None else settings.asr_domain
    if resolved_domain:
        transcription["domain"] = resolved_domain
    if vocab:
        transcription["additional_vocab"] = vocab
    return {"type": "transcription", "transcription_config": transcription}


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of a config. Identifies a job together with audio_sha256."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def raw_path_for(raw_dir: Path, slug: str, digest: str, audio_sha256: str) -> Path:
    """One file per (config, audio) pair -- both, because the transcript is a
    function of both.

    Keyed on the config hash alone, a re-cut talk collides with its own previous
    transcript and I10 refuses the write *after* the job has already run and
    been paid for. Speechmatics job records expire, so that result is simply
    lost. Including the audio hash keeps I10 exactly as strong and lets the
    first cut's transcript stay on disk beside the new one.
    """
    return raw_dir / "asr" / f"{slug}.{digest[:8]}.{audio_sha256[:8]}.json"


def model_takes_vocab(settings, model: str | None = None) -> bool:
    """melia-1 rejects additional_vocab outright, so there is nothing to send."""
    resolved = model if model is not None else getattr(settings, "asr_model", None)
    return resolved != "melia-1"


def current_config(settings, con) -> dict[str, Any]:
    """The config S1 would submit right now, for the settled settings.

    Downstream stages resolve *which* stored transcript is authoritative by
    hashing this -- never by taking the most recent job, which would let a
    diagnostic run silently become the source of truth for fourteen tracks.
    """
    vocab = additional_vocab(con) if model_takes_vocab(settings) else []
    return build_config(settings, vocab)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


@dataclass
class Speechmatics:
    api_key: str
    timeout: float = 60.0
    _session: requests.Session = field(default_factory=requests.Session, repr=False)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def submit(self, audio: Path, config: dict[str, Any]) -> str:
        with open(audio, "rb") as fh:
            response = self._session.post(
                f"{BASE_URL}/jobs",
                headers=self._headers(),
                files={
                    "data_file": (audio.name, fh, "application/octet-stream"),
                    "config": (None, json.dumps(config), "application/json"),
                },
                timeout=self.timeout * 20,  # the upload itself can be slow
            )
        if response.status_code >= 400:
            raise SpeechmaticsError(
                f"submit failed: HTTP {response.status_code}: {response.text[:500]}"
            )
        return response.json()["id"]

    def status(self, job_id: str) -> dict[str, Any]:
        response = self._session.get(
            f"{BASE_URL}/jobs/{job_id}", headers=self._headers(), timeout=self.timeout
        )
        if response.status_code >= 400:
            raise SpeechmaticsError(
                f"status failed: HTTP {response.status_code}: {response.text[:300]}"
            )
        return response.json()["job"]

    def transcript(self, job_id: str) -> dict[str, Any]:
        response = self._session.get(
            f"{BASE_URL}/jobs/{job_id}/transcript",
            headers=self._headers(),
            params={"format": "json-v2"},
            timeout=self.timeout * 5,
        )
        if response.status_code >= 400:
            raise SpeechmaticsError(
                f"transcript failed: HTTP {response.status_code}: {response.text[:300]}"
            )
        return response.json()

    def wait(self, job_id: str, *, interval: float = 30.0, on_tick=None) -> dict[str, Any]:
        waited = 0.0
        while True:
            job = self.status(job_id)
            state = job.get("status")
            if state in TERMINAL:
                return job
            if on_tick:
                on_tick(state, waited)
            time.sleep(interval)
            waited += interval


# --------------------------------------------------------------------------- #
# Stage
# --------------------------------------------------------------------------- #


def transcribe(con, talk, settings, client: Speechmatics, *,
               language: str | None = None, domain: str | None = None,
               model: str | None = None, provisional: bool = False,
               no_vocab: bool = False) -> Path:
    video = con.execute(
        "SELECT id, audio_path, audio_sha256, duration_s FROM videos WHERE slug = ?",
        (talk.slug,),
    ).fetchone()
    if not video:
        raise SystemExit(f"{talk.slug}: not ingested. Run `python -m pipeline.ingest` first.")

    if no_vocab or not model_takes_vocab(settings, model):
        if not no_vocab:
            print(f"  note: {model or settings.asr_model} takes no additional_vocab; "
                  f"the glossary applies at S5 and S6 instead")
        vocab: list[dict[str, object]] = []
    else:
        vocab = _vocab(con, provisional=provisional)
    config = build_config(settings, vocab, language=language, domain=domain, model=model)
    digest = config_hash(config)
    raw_path = raw_path_for(settings.raw_dir, talk.slug, digest, video["audio_sha256"])

    existing = con.execute(
        "SELECT id, status, raw_path FROM asr_jobs WHERE video_id = ? AND config_hash = ?"
        " AND audio_sha256 = ? AND status = 'done'",
        (video["id"], digest, video["audio_sha256"]),
    ).fetchone()
    if existing and Path(existing["raw_path"]).exists():
        print(f"{talk.slug}: already transcribed under this config, nothing to do")
        return Path(existing["raw_path"])

    tc = config["transcription_config"]
    label = tc.get("model") or tc["language"]
    print(f"{talk.slug}: submitting {video['duration_s']/60:.1f} min"
          f"  {label}"
          f"{' domain=' + tc['domain'] if 'domain' in tc else ''}"
          f"  vocab={len(vocab)}  config={digest[:8]}")

    audio = Path(video["audio_path"])
    started = time.monotonic()
    job_id = client.submit(audio, config)
    cur = con.execute(
        "INSERT INTO asr_jobs (video_id, provider_job_id, config_hash, audio_sha256,"
        " status, submitted_at) VALUES (?,?,?,?,?,?)",
        (video["id"], job_id, digest, video["audio_sha256"], "submitted", db.now()),
    )
    job_row = cur.lastrowid
    print(f"  job {job_id} submitted in {time.monotonic() - started:.0f}s")

    def tick(state, waited):
        print(f"  {state} ({waited/60:.0f} min elapsed)")

    job = client.wait(job_id, on_tick=tick)
    if job.get("status") != "done":
        error = json.dumps(job)[:400]
        con.execute(
            "UPDATE asr_jobs SET status='failed', error=?, completed_at=? WHERE id=?",
            (error, db.now(), job_row),
        )
        raise SpeechmaticsError(f"{talk.slug}: job {job_id} ended as {job.get('status')}: {error}")

    # Fetch and persist in one breath -- job results expire, and a transcript we
    # failed to store is a transcript we cannot get back.
    payload = client.transcript(job_id)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise SpeechmaticsError(
            f"{raw_path} already exists; raw ASR output is write-once (I10)"
        )
    raw_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    con.execute(
        "UPDATE asr_jobs SET status='done', raw_path=?, completed_at=? WHERE id=?",
        (str(raw_path), db.now(), job_row),
    )
    words = sum(1 for r in payload.get("results", []) if r.get("type") == "word")
    print(f"  done in {(time.monotonic() - started)/60:.1f} min -- "
          f"{words:,} words -> {raw_path}")
    return raw_path


def _vocab(con, *, provisional: bool) -> list[dict[str, object]]:
    """Gate 1. `additional_vocab` is a submission parameter, so a glossary
    change after transcription means transcribing again -- which is exactly why
    verification stands in front of this stage."""
    verified = con.execute(
        "SELECT count(*) FROM glossary WHERE verified_at IS NOT NULL"
    ).fetchone()[0]
    if verified:
        return additional_vocab(con)

    total = con.execute("SELECT count(*) FROM glossary").fetchone()[0]
    if not provisional:
        raise SystemExit(
            f"refusing to transcribe: no glossary term is verified ({total} pending).\n"
            f"  additional_vocab is fixed at submission, so transcribing now and\n"
            f"  verifying later means transcribing twice.\n"
            f"  Run `python -m pipeline.glossary verify`, or pass --provisional for\n"
            f"  a diagnostic run whose transcript you intend to discard."
        )
    print(f"  WARNING: --provisional -- using {total} UNVERIFIED glossary term(s). "
          f"This transcript is diagnostic only and must be regenerated after Gate 1.",
          file=sys.stderr)
    con.execute("UPDATE glossary SET verified_at = 'provisional' WHERE verified_at IS NULL")
    try:
        return additional_vocab(con)
    finally:
        con.execute("UPDATE glossary SET verified_at = NULL WHERE verified_at = 'provisional'")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    load_env()
    parser = argparse.ArgumentParser(prog="asr", description=__doc__)
    parser.add_argument("--slug", help="one talk; default every talk in talks.toml")
    parser.add_argument("--language", help="override configured ASR language")
    parser.add_argument("--domain", help="override configured domain ('' to clear)")
    parser.add_argument("--model", help="e.g. melia-1 (per-word language, no glossary)")
    parser.add_argument("--no-vocab", action="store_true",
                        help="submit without additional_vocab")
    parser.add_argument("--provisional", action="store_true",
                        help="transcribe with an unverified glossary (diagnostic only)")
    parser.add_argument("--poll-interval", type=float, default=30.0)
    args = parser.parse_args(argv)

    import os

    key = os.environ.get("SPEECHMATICS_API_KEY")
    if not key:
        print("SPEECHMATICS_API_KEY is not set", file=sys.stderr)
        return 1

    settings = load_settings()
    con = db.connect(settings.db_path)
    client = Speechmatics(api_key=key)
    for talk in load_talks(slug=args.slug):
        transcribe(con, talk, settings, client,
                   language=args.language, domain=args.domain, model=args.model,
                   provisional=args.provisional, no_vocab=args.no_vocab)
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
