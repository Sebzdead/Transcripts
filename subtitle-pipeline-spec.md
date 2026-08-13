# Conference Subtitle Pipeline — Design Specification

**Status:** draft v1
**Scope:** 26 recorded talks → 14 subtitle tracks each (English + 13 translations) → YouTube
**Companion project:** `livetranslate` (realtime). This is the *batch* sibling. Shared: glossary format, DeepSeek translator, SQLite/JSONL discipline. Not shared: the ASR transport, the segmenter, or any of the resilience machinery — batch has no clock to race.

---

## 1. Purpose and non-goals

### 1.1 Purpose

Produce publishable, glossary-correct subtitle files for a fixed archive of recorded talks, in fourteen languages, with a human review gate on the English before any translation spend, and full resumability across a multi-day run.

### 1.2 Non-goals

- **No realtime.** No WebSocket, no ring buffer, no failover, no watchdog. If a job fails, it is re-run.
- **No burned-in subtitles.** Output is sidecar SRT only.
- **No speaker-name labelling in output.** Diarization is used internally (§6.2, §9) but speaker tags are not rendered into cues.
- **No translation of the Spanish interpreter audio.** See §9.
- **Not a general-purpose tool.** This targets one archive with one glossary. Generality is a later problem.

### 1.3 Success condition

364 SRT files, each byte-reproducible from the database, each passing the automated gate in §11, uploaded to the correct YouTube video under the correct language tag.

---

## 2. Deliverables

| Artefact | Count | Path |
|---|---|---|
| SRT files | 26 × 14 = 364 | `out/<video_slug>/<yt_lang>.srt` |
| Corrected English transcript | 26 | `out/<video_slug>/transcript.en.txt` |
| Per-video violation report | 26 | `out/<video_slug>/report.md` |
| Archive database | 1 | `archive.db` (SQLite) |
| Raw ASR responses | 26 | `raw/asr/<video_slug>.json` (never mutated) |

---

## 3. Language matrix

Source: **English (`en`)**. Thirteen targets. The critical detail is that **three different code systems are in play** and they disagree. Every code is stored explicitly; nothing is inferred at runtime.

| Language | Internal | DeepSeek prompt name | YouTube track tag | Layout profile | Notes |
|---|---|---|---|---|---|
| Spanish | `es` | Spanish | `es` | `es` | See §3.1 |
| Italian | `it` | Italian | `it` | `it` | |
| French | `fr` | French | `fr` | `fr` | |
| Portuguese | `pt` | Portuguese (Brazilian) | `pt-BR` | `pt` | See §3.1 |
| German | `de` | German | `de` | `de` | ~30% expansion vs EN |
| Mandarin | `cmn` | Simplified Chinese | `zh-Hans` | `zh` | **Three different codes.** See §3.2 |
| Hindi | `hi` | Hindi | `hi` | `hi` | |
| Indonesian | `id` | Indonesian | `id` | `id` | |
| Russian | `ru` | Russian | `ru` | `ru` | |
| Turkish | `tr` | Turkish | `tr` | `tr` | Agglutinative; long tokens |
| Arabic | `ar` | Modern Standard Arabic | `ar` | `ar` | RTL |
| Bengali | `bn` | Bengali | `bn` | `bn` | |
| Urdu | `ur` | Urdu | `ur` | `ur` | RTL, Nastaliq |
| *(source)* | `en` | — | `en` | `en` | Published, not machine-generated |

### 3.1 Regional variant decisions (must be settled before M4)

- **Portuguese:** `pt-BR` or `pt-PT`? These are not interchangeable for a political audience. Recommendation: `pt-BR` on audience size, but this is an editorial call, and the DeepSeek prompt must name the variant explicitly or you will get a drifting mixture.
- **Spanish:** `es` (neutral) vs `es-419` (Latin American) vs `es-ES`. Recommendation: neutral `es` with a glossary that pins the contested terms. Tagging as `es-419` narrows YouTube's auto-selection for Spanish-state viewers for little gain.

### 3.2 The `cmn` trap

`cmn` is the ISO 639-3 code Speechmatics uses. DeepSeek needs the *script* named, not the code. YouTube needs `zh-Hans`. The cue layout module currently resolves `cmn` by primary-subtag lookup, finds nothing, and **silently falls back to the 42-char Latin profile** — which would ship unreadable Chinese subtitles with no error. Required change:

```python
# cue_layout.PROFILES
"cmn": LangProfile("cmn", max_chars_per_line=16, max_cps=9.0, unspaced=True),
```

Add a startup assertion that every configured target resolves to a profile whose `code` matches the requested code exactly — i.e. that no target is silently using the fallback. This is invariant **I9** (§10).

### 3.3 Chinese line breaking

`cue_layout` breaks Chinese at character level with a heuristic penalty list. It is adequate but not good. Adding `budoux` (pure Python, no model download, MIT) as the project's only non-stdlib layout dependency is recommended before publication. Gate this on reviewing 20 sample cues by eye at M6.

---

## 4. Architecture

Nine stages. Every stage is a separate CLI entry point, synchronous, idempotent, and resumable. State lives in SQLite; stages communicate only through the database and the filesystem. No stage may skip its predecessor's gate.

```
S0  ingest      video file      → videos row + audio_sha256 + 16kHz mono WAV
S1  transcribe  WAV             → Speechmatics batch job → raw JSON → words
S2  segment     words           → sentences (with spans, speakers, confidence)
S3  flag        sentences       → language/confidence flags (Spanish bleed, §9)
──────────────────── REVIEW GATE: English frozen here ────────────────────
S4  review      sentences       → local HTML editor → edited_text, reviewed_at
S5  translate   frozen English  → DeepSeek → translations (13 langs)
S6  verify      translations    → glossary rendering check → flags
──────────────────── REVIEW GATE: per-language spot check ────────────────
S7  layout      translations    → cue_layout → cues + violations
S8  emit        cues            → SRT files + srt_sha256
S9  publish     SRT files       → YouTube captions.insert
```

**Why the gates matter:** an error in the English is multiplied by fourteen. An error caught at S4 costs one edit; the same error caught at S8 costs thirteen retranslations and a full re-layout. The pipeline is structured so that the cheap-to-fix stages come first and the expensive stages refuse to run on unreviewed input.

### 4.1 Concurrency

Deliberately minimal. S1 submits all 26 jobs and polls (Speechmatics does the parallelism). S5 runs one thread per language, processing that language's sentences in document order — sentence order matters because each request carries the preceding sentences as context, so sentences within a language cannot be parallelised. 13 threads is the whole concurrency story. Everything else is a `for` loop.

---

## 5. Data model

SQLite, WAL mode, one file. Schema version in `PRAGMA user_version`.

```sql
CREATE TABLE videos (
    id            INTEGER PRIMARY KEY,
    slug          TEXT UNIQUE NOT NULL,      -- e.g. "day2-perspectives-world-economy"
    title         TEXT NOT NULL,
    source_path   TEXT NOT NULL,             -- path to the FINAL export
    audio_sha256  TEXT NOT NULL,             -- of the extracted WAV; see I1
    duration_s    REAL NOT NULL,
    youtube_id    TEXT,
    status        TEXT NOT NULL DEFAULT 'ingested',
    created_at    TEXT NOT NULL
);

CREATE TABLE asr_jobs (
    id              INTEGER PRIMARY KEY,
    video_id        INTEGER NOT NULL REFERENCES videos(id),
    provider_job_id TEXT,
    config_hash     TEXT NOT NULL,           -- hash of transcription_config
    audio_sha256    TEXT NOT NULL,           -- must match videos.audio_sha256
    status          TEXT NOT NULL,           -- submitted|running|done|failed
    raw_path        TEXT,
    submitted_at    TEXT, completed_at TEXT, error TEXT
);

CREATE TABLE words (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos(id),
    idx        INTEGER NOT NULL,
    text       TEXT NOT NULL,
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    confidence REAL,
    speaker    TEXT,
    is_punct   INTEGER NOT NULL DEFAULT 0,
    UNIQUE (video_id, idx)
);

CREATE TABLE sentences (
    id            INTEGER PRIMARY KEY,
    video_id      INTEGER NOT NULL REFERENCES videos(id),
    idx           INTEGER NOT NULL,
    asr_text      TEXT NOT NULL,             -- immutable, as transcribed
    edited_text   TEXT,                      -- NULL until reviewed; wins if set
    start_s       REAL NOT NULL,
    end_s         REAL NOT NULL,
    speaker       TEXT,
    mean_conf     REAL,
    flag          TEXT,                      -- NULL|low_conf|es_bleed|non_speech
    excluded      INTEGER NOT NULL DEFAULT 0,
    reviewed_at   TEXT,
    UNIQUE (video_id, idx)
);

CREATE TABLE translations (
    id               INTEGER PRIMARY KEY,
    sentence_id      INTEGER NOT NULL REFERENCES sentences(id),
    lang             TEXT NOT NULL,
    text             TEXT NOT NULL,
    edited_text      TEXT,
    cache_key        TEXT NOT NULL,          -- see I4
    model            TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    glossary_version TEXT NOT NULL,
    status           TEXT NOT NULL,          -- ok|glossary_miss|failed
    created_at       TEXT NOT NULL,
    UNIQUE (sentence_id, lang)
);

CREATE TABLE translation_cache (
    cache_key  TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE glossary (
    id       INTEGER PRIMARY KEY,
    term_en  TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 2,
    sounds_like TEXT,                        -- JSON array, for Speechmatics
    notes    TEXT,
    version  TEXT NOT NULL
);

CREATE TABLE glossary_renderings (
    glossary_id INTEGER NOT NULL REFERENCES glossary(id),
    lang        TEXT NOT NULL,
    rendering   TEXT NOT NULL,
    PRIMARY KEY (glossary_id, lang)
);

CREATE TABLE cue_runs (
    id             INTEGER PRIMARY KEY,
    video_id       INTEGER NOT NULL REFERENCES videos(id),
    lang           TEXT NOT NULL,
    layout_version TEXT NOT NULL,
    profile_json   TEXT NOT NULL,            -- the exact LangProfile used
    cue_count      INTEGER NOT NULL,
    srt_sha256     TEXT NOT NULL,
    path           TEXT NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE TABLE violations (
    id          INTEGER PRIMARY KEY,
    cue_run_id  INTEGER NOT NULL REFERENCES cue_runs(id),
    sentence_id INTEGER REFERENCES sentences(id),
    kind        TEXT NOT NULL,               -- cps|min_duration|line_overflow|overlap|empty
    severity    TEXT NOT NULL,               -- warn|error
    detail      TEXT NOT NULL
);

CREATE TABLE uploads (
    id                 INTEGER PRIMARY KEY,
    video_id           INTEGER NOT NULL REFERENCES videos(id),
    lang               TEXT NOT NULL,
    yt_lang            TEXT NOT NULL,        -- the tag actually sent
    youtube_caption_id TEXT,
    srt_sha256         TEXT NOT NULL,        -- must match a cue_runs row
    status             TEXT NOT NULL,
    uploaded_at        TEXT,
    UNIQUE (video_id, lang)
);
```

---

## 6. Stage specifications

### S0 — ingest

Input: final exported video files. Output: `videos` row + `work/<slug>.wav`.

```
ffmpeg -i <input> -vn -ac 1 -ar 16000 -c:a pcm_s16le -y work/<slug>.wav
```

16-bit 16 kHz mono WAV is the format Speechmatics batch needs no preprocessing for. Compute `audio_sha256` over the WAV, not the source video — re-exporting the video with different container metadata must not invalidate a transcript, but re-editing the audio must.

Reject ingest if the video is not a final export. This is a process rule, not a code rule, and it is the single most expensive mistake available: **a re-edit after S1 silently invalidates every timestamp in all fourteen languages, with no error anywhere.** I1 catches it at build time, but only if you re-run ingest.

### S1 — transcribe (Speechmatics Batch)

`POST /v2/jobs` with the audio and a config; poll `GET /v2/jobs/{id}` until `done`; fetch the JSON transcript. Store the raw response unmodified; all downstream parsing reads from the stored file, never from a live response.

```json
{
  "type": "transcription",
  "transcription_config": {
    "language": "en",
    "operating_point": "enhanced",
    "diarization": "speaker",
    "additional_vocab": [ ... ],
    "punctuation_overrides": { "sensitivity": 0.5 }
  }
}
```

- **`operating_point: enhanced`** — batch has no latency budget to protect. Always use it.
- **`additional_vocab`** — batch accepts up to 1000 words/phrases per job, against the ~50 the realtime path allowed. The entire glossary fits, with `sounds_like` on names ASR mangles (speaker surnames, `Bolshevik`, `Comintern`, `Trotskyist`, org acronyms). Individual entries longer than six words are dropped silently by the service — validate lengths locally and fail loudly instead.
- **`diarization: speaker`** — required for §9 and useful for Q&A segmentation.
- Retain word-level `start_time`/`end_time`/`confidence`/`speaker`. These are the timing source of truth for all fourteen tracks.

Idempotency: `config_hash + audio_sha256` identifies a job. If a matching `done` row exists, S1 is a no-op.

### S2 — segment

Words → sentences. Boundaries at ASR sentence-final punctuation, subject to:

- **max span 20 s** — split at the longest internal pause if exceeded. Prevents pathological cue counts downstream.
- **min span 0.3 s** — merge forward if shorter.
- **speaker change forces a boundary**, always.
- `start_s` = first word start, `end_s` = last word end. **No padding.** Cue layout owns all timing adjustment; if S2 pads spans, cues will drift out of sync with speech and nobody will be able to work out why.
- `mean_conf` = mean word confidence, stored for S3.

Sentences must be strictly ordered and non-overlapping within a video. Assert it; do not trust the ASR.

### S3 — flag

Automated pre-review triage. Sets `sentences.flag`:

- `low_conf` — `mean_conf < 0.55`
- `es_bleed` — see §9
- `non_speech` — applause, music, laughter markers; candidates for exclusion

Flagged sentences are sorted to the top of the review UI. Nothing is auto-excluded except `non_speech`.

### S4 — review (the English gate)

A local HTML page, served by `http.server` from the same process, backed by the same SQLite file. Per video: sentence list, editable text, audio scrub to the sentence span, flag filter, glossary-term highlighting, exclude toggle.

**Exit condition:** every sentence in the video has `reviewed_at` set, or `excluded = 1`. S5 refuses to run on a video that has not met it. This is the highest-leverage twenty minutes per talk in the entire pipeline.

Editing `edited_text` after S5 has run must invalidate the affected translations. Enforced by I4: the cache key includes the source text, so an edit produces a different key and the stale row is recognised as stale.

### S5 — translate (DeepSeek)

Per language, per video, sentences in document order.

**Request shape.** Batch 10–20 sentences per request, each with an explicit integer id. System prompt fixes the target language and variant, the register (spoken political address, not literary prose), and the glossary block for terms appearing in this batch. User message carries the previous 2 sentences as context (marked as context, not for translation) plus the batch.

**Response contract.** JSON object mapping id → translation, nothing else. Then:

1. Parse. On parse failure, retry once with a stricter instruction, then fall back to one-sentence-per-request.
2. **Validate the id set exactly.** Missing ids and extra ids are both errors. Retry missing ids individually. *Never* zip the response array against the input array — segment count drift is the single most common failure mode in batch LLM translation and positional matching turns it into silent misalignment that survives to publication.
3. Reject any translation that is empty, or is byte-identical to the English source for a non-Latin target (a reliable signal the model echoed rather than translated).

**Caching.** `cache_key = sha256(source_text | lang | glossary_version | prompt_version | model)`. Check `translation_cache` before every call. Consequences: reruns are free, a prompt change invalidates cleanly and globally, a glossary bump invalidates cleanly and globally, and a single edited English sentence invalidates exactly thirteen translations rather than a whole video.

**Length pressure.** Where a sentence's characters-per-second budget is already known to be tight (`len(source) / span > 17`), add an explicit instruction to the prompt: *this rendering must fit N characters or fewer*. Cheaper than discovering it at S7 and retranslating. Feed the S7 `cps` violation list back into a second pass for the sentences that still overflow.

### S6 — verify

For each translation whose source sentence contains a glossary term, assert the target rendering appears. Miss → `status = 'glossary_miss'`, surfaced in the report. Case- and diacritic-insensitive matching; for Arabic/Urdu, normalise before comparison.

This is not a translation-quality check — it is a *terminology discipline* check, and it is the only automated quality signal available across thirteen languages where nobody on the team reads most of them.

### S7 — layout

`cue_layout.layout_track(sentences, profile_for(lang))`. Pure, offline, free, re-runnable. Excluded sentences are dropped before layout. Persist `cue_runs` + `violations`.

Because layout is pure, **the rules can be retuned and all 364 tracks rebuilt in seconds with zero API spend.** This is why layout is a separate stage rather than folded into emit.

### S8 — emit

`format_srt(cues)` → `out/<slug>/<yt_lang>.srt`, UTF-8, **no BOM**, CRLF. Record `srt_sha256`. Filenames use the *YouTube* tag, so `zh-Hans.srt` not `cmn.srt` — the filename is what a human will check against the upload dialogue.

Also emit `report.md` per video: cue counts by language, violation counts by kind and severity, glossary miss list, excluded sentence list.

### S9 — publish

`captions.insert` via the YouTube Data API, one call per track. 364 calls.

- **Check quota before assuming a single-pass run is possible.** `captions.insert` is among the most expensive operations in the API and the default daily quota is not large. Pace the run across days, or request an increase in advance. Discovering this at upload time turns an afternoon into a fortnight.
- `snippet.language` = the **YouTube tag** from §3, never the internal code.
- `snippet.name` = the language's endonym (`Español`, `العربية`, `中文（简体）`), which is what viewers see.
- Upload the English track too. YouTube's own ASR on this material will be worse than a reviewed transcript, and an English track is a prerequisite for viewers using auto-translate on top.
- Record `youtube_caption_id`; re-running S9 updates rather than duplicates.

---

## 7. Glossary

Extends the `livetranslate` TSV to thirteen columns. Additions:

- `sounds_like` column, used only for `additional_vocab` in S1 — a distinct concern from translation rendering, and mixing them will cause confusion. Speaker surnames belong here.
- `version` string, bumped on any change, participating in every cache key.
- Priority 1 terms are guaranteed into `additional_vocab`; with a 1000-entry cap this will not bind, but keep the field.

Terms to seed from the existing project glossary plus: conference-specific org names, speaker names, session titles, and every non-English proper noun appearing in the programme.

---

## 8. Repository layout

```
subtitle-pipeline/
  pipeline/
    __init__.py
    db.py             # schema, migrations, connection helpers
    ingest.py         # S0
    asr.py            # S1  — Speechmatics batch client
    segment.py        # S2
    flag.py           # S3
    review.py         # S4  — local HTML review server
    translate.py      # S5  — DeepSeek client, batching, cache
    verify.py         # S6
    cue_layout.py     # S7  — pure; already written and tested
    emit.py           # S8
    publish.py        # S9  — YouTube Data API
    glossary.py
    config.py
  tests/
    test_cue_layout.py    # 33 tests, no keys required
    test_segment.py
    test_translate.py     # id-drift, cache-key, parse-failure paths
    test_emit.py
  glossary.tsv
  config.toml
  archive.db
```

Runtime dependencies: `requests` (or stdlib `urllib`), `google-api-python-client` for S9 only, optionally `budoux` for S7. Everything else stdlib. Consistent with the constraint the rest of the project runs under.

---

## 9. The Spanish interpreter problem

**Situation.** Recordings are English-language talks, but interpreter microphones carry Spanish, and that Spanish is present in the recorded mix.

**Why it matters.** Speechmatics configured `language: en` does not skip Spanish speech — it transcribes it as phonetic English garbage. That garbage then flows into thirteen translations, at cost, and lands in published subtitles. It will not fail loudly anywhere.

**Mitigations, in order of preference:**

1. **Fix it at source (best).** If the desk can provide a floor-English feed without interpreter return, use it. One conversation with the audio engineer removes the problem entirely and is worth having before writing any of the detection code below. Check whether the multitrack recordings already contain a clean English bus.

2. **Diarization + speaker classification.** Speakers are separated by S1. Interpreters are consistent speakers with distinctive turn patterns. For each speaker label, take the concatenated transcript text and ask DeepSeek to classify it as coherent English or not — one cheap call per speaker per video, roughly 100 calls total. Mark the interpreter speakers' sentences `es_bleed`, `excluded = 1`, presented for confirmation at S4.

3. **Confidence threshold (backstop).** Spanish transcribed as English produces low mean word confidence. `mean_conf < 0.55` already triggers `low_conf` in S3, which routes it to the top of the review queue. This will catch a large share of the bleed even if (2) is skipped, at the cost of manual work.

4. **Content duplication (backstop).** Where interpreters are rendering English *into* Spanish, the content is by definition a duplicate of speech already captured. Dropping it loses nothing.

**Open question that changes the design:** are any of the 26 talks *delivered* in Spanish with English interpretation on mic? If so, that video's source language flips, the English track becomes a transcription of the interpreter rather than the speaker, and its accuracy expectations are different. This must be settled per video at ingest and recorded on the `videos` row.

---

## 10. Invariants

Assertions in code, not conventions in prose.

| # | Invariant |
|---|---|
| **I1** | No SRT may be emitted for a video whose current `audio_sha256` differs from the one its transcript was produced from. |
| **I2** | S5 refuses any video with unreviewed, non-excluded sentences. |
| **I3** | Sentences within a video are strictly ordered and non-overlapping. |
| **I4** | `cache_key` is a pure function of source text, language, glossary version, prompt version, and model. Any change to any of them invalidates. |
| **I5** | `layout_track` is pure and deterministic: same input, byte-identical output, forever. |
| **I6** | No cue spans more than one sentence. |
| **I7** | Cues within a track never overlap; gaps are ≥ `min_gap`. |
| **I8** | S9 uploads only a file whose sha256 matches a recorded `cue_runs` row. |
| **I9** | Every configured target resolves to a layout profile whose `code` equals the requested code. No silent fallback. |
| **I10** | `raw/asr/*.json` is write-once. Re-transcription writes a new file; it never overwrites. |

---

## 11. Acceptance criteria

| # | Criterion | Automated |
|---|---|---|
| 1 | All 26 videos have a completed, reviewed English transcript | Yes — S4 exit condition |
| 2 | Zero `error`-severity violations across all 364 tracks | Yes — `violations` query |
| 3 | `cps` warnings affect < 2% of cues per language | Yes — report query |
| 4 | Glossary rendering rate ≥ 95% per language | Yes — S6 |
| 5 | Every SRT parses in a third-party validator and round-trips | Yes — test |
| 6 | Spot check: 20 random cues per language reviewed by a speaker for es/fr/de/pt/it/ru | No — human, and only for the six languages the team can actually read |
| 7 | Chinese line breaks reviewed by eye (20 cues) before publication | No — human, gates the `budoux` decision |
| 8 | Full rebuild from `archive.db` reproduces all 364 files byte-identically | Yes |
| 9 | Uploaded track language tags match §3 exactly on all 26 videos | Yes — verify via `captions.list` |

Criterion 8 is the one that proves the architecture. If it holds, any rule can be retuned and the whole archive rebuilt without touching an API.

---

## 12. Milestones

| M | Deliverable | Gate |
|---|---|---|
| **M0** | Schema, config, glossary migration to 13 columns | Schema round-trips; glossary loads |
| **M1** | S0–S2 on one pilot talk | Word timestamps sane; sentence spans non-overlapping |
| **M2** | S3–S4 review UI | One talk fully reviewed end to end |
| **M3** | S5 on the pilot, **two languages only** (es, de) | Id-drift and cache paths exercised; cost per talk measured |
| **M4** | Regional variant decisions settled (§3.1); S6 | Glossary rate ≥ 95% on the pilot |
| **M5** | S7–S8 for all 14 languages on the pilot | 14 SRTs; violation report reviewed |
| **M6** | Pilot published to one unlisted YouTube video | All 14 tracks selectable and correctly labelled; §3.3 decision made |
| **M7** | Full run, 26 videos | Acceptance criteria 1–5, 8 |
| **M8** | Publication | Criteria 6, 7, 9 |

**M3 is the real go/no-go.** It is the first point where per-talk cost is measured rather than estimated, and where the translation quality of DeepSeek on this specific register is visible. Extrapolate 26 × 13 from it before committing.

---

## 13. Cost model

Fill from current price sheets at M3; the shape matters more than the numbers.

```
ASR      = total_audio_hours × enhanced_rate
           total_audio_hours ≈ 26 × mean_talk_hours

Translate= 26 × sentences_per_talk × 13 × (in_tokens + out_tokens) × rate
           in_tokens  ≈ sentence + 2 context sentences + glossary block + system
                      ≈ 4–6× the sentence itself — context is the dominant cost
           out_tokens ≈ 1.0–1.6× sentence tokens, language-dependent

Layout   = 0
Upload   = 0 (quota, not money)
```

Two levers if M3 comes in high: reduce context from 2 sentences to 1 (measurable quality cost — test it), or raise the batch size so the system prompt and glossary block amortise across more sentences. The second is nearly free and should be pushed as far as id-drift reliability allows. The cache means a rerun costs nothing, so the first full run is the only run you pay for.

---

## 14. Open questions

1. Portuguese and Spanish regional variants (§3.1) — editorial decision, blocks M4.
2. Any talks delivered in Spanish rather than English (§9) — blocks M1.
3. Is a clean floor-English feed available from the multitrack recordings (§9.1)? Blocks nothing but changes how much of §9 needs building.
4. YouTube `captions.insert` quota — confirm the daily unit cost and current project quota before M6, not before M8.
5. Are the 26 videos final exports? If any are still being edited, they are ineligible for ingest (I1).
6. Does the archive have on-screen text or slides that need subtitle-adjacent treatment? Out of scope as written, but cheaper to know now.
7. Speaker names in Q&A — currently unrendered. Confirm that's the editorial preference for a conference archive; some publishers prefer `- Speaker:` prefixes for multi-voice segments.
