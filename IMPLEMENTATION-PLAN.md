# Conference Subtitle Pipeline — Implementation Plan

**Status:** agreed, ready to build
**Supersedes:** `subtitle-pipeline-spec.md` wherever the two conflict
**Vocabulary:** `CONTEXT.md`

---

## 0. What changed from the spec, and why

The spec was written against assumptions the archive does not meet. Four of its
subsystems are now deleted outright and one is inverted. Recorded here so nobody
rebuilds them from the spec by accident.

| Spec | Reality | Consequence |
|---|---|---|
| 26 talks, ~45 min each | 23 Finished Cuts, mean **2.5 h**, longest **4h16m** | ~57 h of audio, ~33,000 sentences |
| Review UI (S4), per-sentence HTML editor | Editable transcript file, round-tripped | **S4 deleted**, replaced by export/import pair |
| Spanish-interpreter subsystem (§9) | Bilingual ASR labels Spanish as Spanish | **§9 deleted entirely** |
| YouTube publish (S9), quota planning | SRT files are the product | **S9 deleted**, `uploads` table dropped |
| Cost is the M3 go/no-go gate | Whole archive costs **$15–50** | **Cost model deleted**; time and correctness are the constraints |
| Glossary built mid-pipeline | `additional_vocab` is a job parameter | **Glossary inverted to first gate**, before ASR |
| `cmn` missing from `PROFILES`, silent fallback | Already present in `cue_layout.py:112` | §3.2's required change is already done |
| 13 translation threads | DeepSeek allows **2,500 concurrent** | Parallelise across talks too: 299 streams |

Everything else in the spec — the data model's shape, the layout stage, the
invariants, the id-drift discipline in translation — survives intact and is good.

---

## 1. Settled decisions

**Corpus.** 23 Finished Cuts. Batch run, not arrival-driven: the pipeline is
built and proven on one pilot, then run over everything once editing finishes.
Only files under `Finished/` are eligible input (I1). The count is config, never
a constant in code.

**Published unit.** One Finished Cut = one video = 14 tracks. Never subdivided;
if a Session must become several videos, that split happens in the edit,
upstream. **23 × 14 = 322 SRT files.**

**Pilot.** `Recordings/Multipolarity/Multipolarity.wav` — 150 min, 16 kHz mono,
with its leadoff at `Multi-polarity  lead off 2026 - leadoff.md` (5,655 words).

**Languages.** All 13 targets plus English. Spanish is **neutral `es`**.
Portuguese is **`pt-BR`** (confirmed). **No speaker labels** in output
(confirmed); diarization stays on for segmentation only.

**Human gate.** Exactly one, and it is the whole quality story: you read
`transcript.en.md`, delete the Spanish, fix what's wrong, and run `approve`.
Nothing downstream is checked by anyone. Translation is trusted.

**Register.** Political address to an assembly of comrades. Pinned per language
in the system prompt, with the address form named explicitly. 5 sentences of
preceding context.

**Model.** `deepseek-v4-flash`, with a `v4-pro` diff on the pilot to confirm.

**Not built:** review UI, interpreter classification, YouTube upload, cost gating.

---

## 2. Architecture

Eight stages. Each a CLI entry point, synchronous, idempotent, resumable. State
in SQLite; stages communicate only through the database and filesystem.

```
S0  ingest      Finished Cut       → videos row + FLAC 16k mono + audio_sha256
G   glossary    leadoff document   → terms + sounds_like + 13 renderings
────────────────── GATE 1: you verify the glossary ──────────────────
S1  transcribe  FLAC + vocab       → Speechmatics → raw JSON → words
S2  segment     words              → sentences (spans, speakers, per-sentence lang)
S3  export      sentences          → transcript.en.md + transcript.en.suspect.md
────────────────── GATE 2: you edit, then `approve <slug>` ──────────────────
S4  import      edited transcript  → edited_text / excluded / approved_at
S5  translate   approved English   → DeepSeek → translations (13 langs)
S6  verify      translations       → glossary rendering check
S7  layout      translations       → cue_layout → cues + violations
S8  emit        cues               → 14 SRT files + report.md
```

Gate 1 must precede S1 because `additional_vocab` is a submission parameter —
a glossary change after transcription means re-transcribing. Gate 2 must precede
S5 because an error in the English multiplies by fourteen.

### Concurrency

**Batches are fully independent.** Context comes from the *transcript*, not from
previous translations, so a batch never waits on another. The spec assumed
otherwise and serialised each language; measured, that is the difference between
two hours and eight seconds for one language.

DeepSeek limits by concurrency (2,500 on flash), not by request rate. Cap at 64
in flight to stay polite. Everything else is a `for` loop.

### Reasoning is off, and that is a cost decision

`thinking = "disabled"`. With reasoning on, one talk into one language cost
**2.09M output tokens** — about 1,335 per sentence, against roughly 26 tokens of
actual translation — and four batches spent the whole 32k budget thinking and
returned nothing.

Disabled is 16× faster, ~59× cheaper, and slightly *more faithful*: both
reasoning modes inserted "camaradas" into "welcome everyone", applying the
register instruction to add a word the speaker never said.

The mode is folded into the model identifier for caching (`flash:disabled`), so
changing it invalidates every translation — which is correct, because it changes
them. Note also that thinking mode silently ignores `temperature`.

---

## 3. Stages

### S0 — ingest

Input `Finished/<name>.mp4` (or the already-extracted WAV for the three that
exist). Output FLAC, and a `videos` row.

```
ffmpeg -i <input> -vn -ac 1 -ar 16000 -c:a flac -y work/<slug>.flac
```

FLAC over WAV: lossless, ~⅓ the size, and Speechmatics accepts it — which
matters when uploading 23 multi-hour files. `audio_sha256` is computed **over the
FLAC**, not the source video: re-exporting with different container metadata must
not invalidate a transcript, but re-editing the audio must.

Hard check: reject any source path not under `Finished/`. Re-editing after S1
silently invalidates every timestamp in fourteen languages and fails loudly
nowhere — this is the single most expensive available mistake.

Slugs are explicit in config, never derived. `building_the_rci.mp4` and
`Build The RCI.mp4` are the same talk and no rule maps between them.

### G — glossary

Per talk, extract from that talk's leadoff document; accumulate into **one global
glossary**. Markdown, docx, pdf and txt all in scope (`Morals.txt` is plain,
`Multipolarity` is markdown with `**bold**` to strip).

1. Extract candidate terms: proper nouns, organisation names, theoretical
   vocabulary, speaker surnames.
2. Deduplicate against existing terms. Only the **delta** goes to you.
3. Generate `sounds_like` for names ASR mangles, and 13 renderings via DeepSeek.
4. Emit `glossary.tsv` — one row per term, `sounds_like` plus the six renderings
   you can read (es/fr/de/pt/it/ru) visible; the other seven frozen but hidden.
5. **You verify. `glossary_version` is bumped and frozen.**

Validate entry length locally: Speechmatics silently drops `additional_vocab`
entries over six words. Over-long terms are **left out of `additional_vocab` and
reported**, not rejected from the glossary — the six-word cap belongs to that one
submission parameter, while the term itself still fixes translation at S5 and is
still checked at S6. Refusing the whole glossary over *The Economic and
Philosophical Manuscripts of 1844* would delete a real entry to satisfy a
constraint that does not apply to it. The 1,000-entry cap will not bind (806).

### S1 — transcribe

**Settled at M2 by measurement, not argument.** See §9 for the evidence.

```json
{
  "type": "transcription",
  "transcription_config": {
    "model": "melia-1",
    "language": "multi",
    "language_hints": ["en", "es"],
    "diarization": "speaker"
  }
}
```

Melia 1 labels language **per word**. That is the only property that can
separate an Interpreted Contribution from its English rendering, because the two
alternate at sentence granularity and no time range divides them.

Melia **rejects** `additional_vocab` and `punctuation_overrides` with an HTTP
400, so the glossary never reaches ASR. Measured cost on the pilot: five extra
proper-noun recognitions in 19,859 words. The glossary still does its real work
downstream in the S5 prompt and the S6 check — only `sounds_like` is lost.

Rejected, with reasons:

| Config | Why not |
|---|---|
| `language: "es"`, `domain: "bilingual-en"` | Tags **every** word `es` regardless of content — the tag is the pack's name, not a detection. Also degraded English: dropped words, lost proper-noun capitals, changed meaning. |
| `language: "en"` | Spanish arrives interleaved with correct English at sentence granularity, and confidence does not separate it (0.970 vs 0.990). Uncleanable without reading every line. |
| `language: "auto"` | Picks one language for the whole file; rejects the job outright when two appear in similar proportions. |

**Melia carries no usable confidence** — every word scores 1.000. `low_conf`
flagging is therefore inert, and the Word Language tag is the only automated
signal S3 has. This is not a regression: confidence gave no separation under
`en` either.

Store the raw response unmodified at `raw/asr/<slug>.<config_hash>.json`,
write-once (I10). Keying on the config hash means re-transcribing under a
different configuration writes a new file and can never overwrite an existing
one. **Fetch and persist in the same run that polls** — Speechmatics expires job
records, and a transcript not stored is a transcript not recoverable.

Idempotency: `config_hash + audio_sha256` identifies a job. A matching `done`
row makes S1 a no-op.

Throughput measured on the pilot: 150 min of audio transcribed in **1.1 min**
including a 147 MB upload (against 6.8 min for `enhanced`). The 4h16m cut is
not at risk.

Store the raw response unmodified at `raw/asr/<slug>.json`, write-once (I10). All
downstream parsing reads the stored file, never a live response. Retain
word-level `start_time` / `end_time` / `confidence` / `speaker` / `language` —
these are the timing source of truth for all fourteen tracks.

Idempotency: `config_hash + audio_sha256` identifies a job. A matching `done` row
makes S1 a no-op.

### S2 — segment

Words → sentences at ASR sentence-final punctuation, subject to:

- max span **20 s** — split at longest internal pause
- min span **0.3 s** — merge forward
- **speaker change forces a boundary**, always
- **language change forces a boundary**, always — a sentence is never mixed
- `start_s` = first word start, `end_s` = last word end, **no padding**; cue
  layout owns all timing adjustment
- `mean_conf` = mean word confidence
- `lang` = the dominant word language (`en` or `es`)

Assert strict ordering and non-overlap (I3). Do not trust the ASR.

### S2b — correct

Melia 1 refuses `additional_vocab` (HTTP 400, re-verified against the live API on
2026-08-18), so the glossary's `sounds_like` never reaches ASR and proper nouns
come back mangled. The first cut proved this the expensive way: **eleven of the
34 garbled passages were terms already in the glossary, verified, with correct
phonetics** — Irving Fisher, Bishop Berkeley, Jeans, Eddington, Meyerhold, Isaak
Babel, Alan Woods, Trotsky, Kautsky, Djilas, Engels. Every ASR job logged
`vocab=0`.

So the repair happens after ASR instead, from `corrections.tsv`. Like layout it
is pure, offline and free: `corrected_text` is recomputed from `asr_text` every
run, so a rule can be withdrawn as easily as added and the archive re-corrected
in seconds with no API spend.

Two rules about the rules:

1. **Every entry must be attested** in a transcript, never guessed. 39 rules,
   all traceable to `GARBLES.md`.
2. **`scope`** confines a rule to one talk when the wrong form is a real word
   elsewhere. `Leibniz` is Liebknecht in *social-democracy* and the actual
   Leibniz in *enlightenment*; `Lennon` is Lenin in *multipolarity* and could be
   John Lennon in *art*.

Matching is case-insensitive, on word boundaries, in a **single combined pass**
sorted longest-pattern-first — so no rule can fire on text another rule just
produced, and the result does not depend on the order of the file.

`sounds_like` in the glossary and rules here answer different questions and must
not be confused: the first tries to stop a mangling on the way *in* (and cannot,
under Melia), the second repairs one that already happened.

### S3 — export transcript

Two files. The main transcript, one sentence per line, stable prefix:

```
[0041] 00:14:22 S1     Comrades, since the collapse of the Soviet Union…
[0042] 00:14:31 S1     …the United States has stood as the sole superpower.
[0043] 00:14:38 S2 ES  Compañeros, desde el colapso de la Unión Soviética…
[0044] 00:14:46 S1 ⚠   [conf 0.41] the coming turn is decisive
```

`⚠` marks low confidence, `ES` marks Spanish, non-speech markers are shown here
but never reach subtitles. **Edit anything after the prefix; never touch the
prefix.**

And `transcript.en.suspect.md` — only the Spanish-tagged and low-confidence
lines. This is what makes a 2h30m talk a two-page read instead of a 1,500-line
one, and it is where nearly all of your attention should go.

### GATE 2 — your edit, then `approve <slug>`

- **Delete a line** → excluded from translation. The row and its timing are kept,
  so it is recoverable and auditable rather than gone.
- **Rewrite a line** → becomes `edited_text`; timing unchanged.
- **Split or merge lines** → **rejected on import**, with an error naming the
  line. Both need interpolated timing, and interpolated timing has no
  correctness check. Rewrite in place instead and let cue layout re-wrap — it is
  built for exactly that.

`approve <slug>` validates every prefix, reports *n edited, n excluded, n
unchanged*, and stamps `videos.approved_at`. S5 refuses any talk without it (I2).

### S5 — translate

Per language, per talk, sentences in document order. `lang = 'es'` sentences are
never translated — they should not have survived Gate 2.

**Request.** Batch 15 sentences, each with an explicit integer id. System prompt
fixes target language and variant, register, address form, and the glossary block
for terms in this batch. User message carries the **5 preceding sentences** as
marked context, not for translation.

**Register is the highest-leverage line in the prompt.** Most targets force a
decision English does not: `Sie`/`du`, `tú`/`usted`, `vous`/`tu`. Get it wrong
and an address to comrades lands stiff or chummy — consistently, for an entire
talk. Name the address form per language explicitly.

**Response contract.** JSON object mapping id → translation, nothing else.

1. Parse. On failure retry once with stricter instruction, then fall back to
   one sentence per request.
2. **Validate the id set exactly.** Missing and extra ids are both errors; retry
   missing ids individually. *Never* zip the response array against the input
   array — count drift is the most common failure in batch LLM translation, and
   positional matching turns it into silent misalignment that survives to
   publication.
3. Reject any translation that is empty, or byte-identical to the English source
   for a non-Latin target — a reliable signal the model echoed rather than
   translated.

**Caching.** `cache_key = sha256(source_text | lang | glossary_version |
prompt_version | model)`. Reruns are free; a prompt or glossary bump invalidates
cleanly and globally; one edited English sentence invalidates exactly thirteen
translations (I4).

The system prompt and glossary block form a stable cacheable prefix — DeepSeek's
cache-hit rate is 50× cheaper than a miss, so keep that prefix byte-stable across
a language's run.

**Length pressure.** Where `len(source) / span > 17`, instruct the model to fit
N characters. Feed S7's `cps` violations back into a second pass.

### S6 — verify

For each translation whose source contains a glossary term, assert the rendering
appears. Miss → `status = 'glossary_miss'`, surfaced in the report. Case- and
diacritic-insensitive; normalise Arabic and Urdu before comparison.

Not a translation-quality check — a **terminology discipline** check, and the
only automated signal across the seven languages nobody on the team reads.

### S7 — layout

**Chinese/Japanese/Thai line breaking uses `budoux`.** Every character is a legal
break point in an unspaced script and most are terrible ones: without a
segmenter, 29.7% of two-line Chinese cues split a word in half, including
社会主义 (socialism). With it, 0.3%.

It is a *penalty*, not a prohibition (`_PHRASE_PENALTY = 120`, sized against
`_DISTANCE_PENALTY = 300`), so a phrase wider than the line still wraps rather
than failing. Optional dependency: if `budoux` is absent the older heuristics
still apply and layout degrades rather than breaks. `LAYOUT_VERSION = 2`.

`cue_layout.layout_track(sentences, profile_for(lang))`. Pure, offline, free.
Excluded sentences and non-speech markers dropped before layout. Persist
`cue_runs` + `violations`.

Startup assertion (I9): every configured target resolves to a profile whose
`code` equals the requested code exactly. No silent fallback.

Because layout is pure, all 322 tracks rebuild in seconds with zero API spend.
That is why it is a separate stage.

### S8 — emit

`out/<slug>/<yt_lang>.srt` — UTF-8, **no BOM**, CRLF. Filenames use the
**YouTube tag**: `zh-Hans.srt`, not `cmn.srt`. Record `srt_sha256`.

Always writes every file, reports all violations, and **exits non-zero** if any
are error-severity. It must not refuse: with 322 files you want the whole build
plus a summary, and S5's cps second pass needs the violation list to exist.

Also `report.md`: cue counts by language, violations by kind and severity,
glossary misses, excluded sentences.

---

## 4. Schema changes

From the spec's model:

- **`uploads` — dropped.** No S9.
- **`videos`** — add `approved_at TEXT`, `leadoff_path TEXT`.
- **`words`** — add `language TEXT` (from the bilingual pack).
- **`sentences`** — add `lang TEXT NOT NULL`; `flag` narrows to
  `NULL|low_conf|non_speech` (`es_bleed` is gone — Spanish is now a `lang`, not a
  flag). **Schema v2 adds `corrected_text TEXT`** — the machine-correction layer
  written by S2b. Three text columns in precedence order **edited > corrected >
  asr**, resolved in exactly one place, `db.effective_text`.
- **`asr_jobs`, `translations`, `translation_cache`, `glossary`,
  `glossary_renderings`, `cue_runs`, `violations`** — unchanged.

Schema version in `PRAGMA user_version`. WAL mode.

---

## 5. Invariants

| # | Invariant | Change |
|---|---|---|
| I1 | No SRT emitted for a talk whose current `audio_sha256` differs from the one its transcript came from | now over the FLAC |
| I2 | S5 refuses any talk without `approved_at` | was: unreviewed sentences |
| I3 | Sentences strictly ordered and non-overlapping within a talk | — |
| I4 | `cache_key` is a pure function of source text, language, glossary version, prompt version, model | — |
| I5 | `layout_track` is pure and deterministic: same input, byte-identical output, forever | — |
| I6 | No cue spans more than one sentence | — |
| I7 | Cues never overlap; gaps ≥ `min_gap` | — |
| I8 | *(dropped — no upload)* | — |
| I9 | Every configured target resolves to a profile whose `code` equals the requested code | — |
| I10 | `raw/asr/*.json` is write-once | — |
| **I11** | **Transcript import rejects a duplicate id, an unknown id, or any unparseable non-blank line below the body. A missing id is a deletion, not an error.** | **new — this is what makes the round trip safe** |
| **I12** | **S2b never writes `asr_text` and never overrides `edited_text`. `corrected_text` is recomputed from `asr_text` on every run, so withdrawing a rule reverts the sentence.** | **new — the property that makes corrections safe to add** |

---

## 6. Milestones

| M | Deliverable | Gate |
|---|---|---|
| ~~M0~~ | ✅ Repo restructure; venv on Python 3.12; schema | 112 tests green |
| ~~M1~~ | ✅ S0 + G on Multipolarity; 50 terms, 13 languages | **awaiting your `glossary verify`** |
| ~~M2~~ | ✅ S1 settled: `melia-1`, per-word language | 5 configs measured; duration risk closed |
| ~~M3~~ | ✅ S2 + S3; 1,766 sentences, 1,626 en / 140 es | **awaiting your read of `transcript.md`** |
| ~~M4~~ | ✅ S4 import + `approve` | Round trip proven on real data: edit, delete, restore; split/bare/unknown refused |
| ~~M5~~ | ✅ S5 + S6 + S7 + S8 on `es` | **`out/multipolarity/es.srt`, 2,425 cues** |
| ~~M6~~ | ✅ All 14 tracks on Multipolarity, 33,241 cues | **zero errors; `budoux` decision is yours** |
| ~~M7~~ | ✅ 17 talks, 238 tracks, 518,878 cues | cps 1.6%; 43 errors in 3 talks; 5 talks still to edit |
| ~~M8~~ | ✅ **Archive complete — 23 talks, 322 tracks, 707,702 cues** | cps 1.8%; 43 errors (0.006%); 1 sentence untranslated in 1 track |

**M2 is the real go/no-go** — it decides the ASR configuration everything else
depends on, and re-transcribing 57 hours after the fact is the most expensive
correction available. **M5 is the proof** — the first point where the whole chain
has run end to end on real material.

---

## 7. Open and at risk

1. ~~Speechmatics job duration limit.~~ **Closed at M2.** 150 min transcribed in
   1.1 min wall clock. No chunk-and-stitch needed.
2. ~~Bilingual pack + `additional_vocab`.~~ **Closed at M2.** Moot — the
   bilingual pack was rejected on other grounds, and `melia-1` takes no vocab at
   all. Measured cost: 5 proper nouns in 19,859 words.
3. **Melia 1 is in production preview.** It is now load-bearing. If it is
   withdrawn or changed, the fallback is `language: "en"` plus manual removal of
   the Spanish, which the pilot shows is laborious but possible. Re-transcribing
   the archive costs about ten dollars and an afternoon.
4. ~~What happens to the Spanish.~~ **Checked automatically, verdict yours.**
   `transcript.review.md` now pairs every Spanish passage with the English that
   follows it and flags any that has none. The pilot: 107 passages, **zero**
   without an English rendering. The instruction "keep the Spanish" is recorded
   but its *scope* is still open — see 5.
5. ~~Does "keep the Spanish" mean translate it too?~~ **Settled: yes, translate
   it.** Repeating the Spanish/English sentence pairs across the tracks is
   acceptable. The rule for S5 is therefore: **every sentence translates from
   its own language**, and passes through *unchanged* when the target equals the
   source — so a Spanish sentence appears verbatim in the `es` track and an
   English one verbatim in `en`. No sentence is ever excluded for being Spanish.
6. **Melia emits no non-speech markers at all** — only `word` and `punctuation`.
   The applause/laughter decision is therefore moot; there is nothing to drop
   and `non_speech` never fires.
5. ~~Portuguese variant, speaker labels.~~ **Both confirmed**: `pt-BR`, no
   labels.
4. **Speaker labels — unanswered.** Assumed none, per the spec's non-goal.
   Diarization stays on for segmentation regardless. Affects S8 only; cheap to
   add later since layout is pure.
5. **DeepSeek balance is $6.61.** Ample for the pilot (<$2), short of the full
   archive ($15–50). Top up before M7.
6. ~~20 of 23 Finished Cuts do not exist yet.~~ **Closed.** All 23 are edited and
   ingested. The seventeen already processed have since had their source WAVs and
   leadoff documents cleared off disk; `talks.toml` still names them, and the
   FLACs in `work/` plus the database hold everything the pipeline needs.
7. **A global glossary means a global cache key.** Adding the last five talks'
   214 terms bumped `glossary_version` (`g-1bcfc9645718`), which by I4
   invalidates the translation cache for the eighteen earlier talks. Nothing
   recomputes on its own and the 252 SRTs on disk are untouched — but re-running
   `translate` on an old talk now retranslates it from scratch rather than
   hitting cache. That is the designed price of one accumulating glossary, and
   the alternative (per-talk glossaries) was rejected because "permanent
   revolution" must come out identically in Turkish in all 23 talks.
7. **Speechmatics rate unconfirmed** ($0.13–0.30/hr from public sources). Your
   portal shows what the two existing jobs cost, which settles it exactly.

---

## 8. Budget

~57 h of audio, ~500,000 words, ~33,000 sentences, ~665k source tokens.

| | |
|---|---|
**Measured on the pilot at M5**, not estimated. One 2.5 h talk into Spanish:
110 calls, 70k input tokens, 35k output tokens, 8.2 seconds, about **$0.02**.

| | |
|---|---|
| ASR (57 h, `melia-1`) | $7–17 |
| Translation, 13 langs × 23 talks, reasoning **off** | ≈ $6 |
| cps repair pass | ≈ $0.30 |
| Layout, emit | $0 |
| **Total** | **$15–35** |

**Actual, archive complete: about $10.** The last five talks cost roughly $1.30 in
translation (9,959 calls, 5.77M in, 2.84M out) plus $1.50–3.50 of ASR for 11.6 h.

**With reasoning on this would have been ~$180**, and the first Spanish run took
5m33s instead of 8s. That single setting is the whole cost model; nothing else on
this project is worth optimising.

Cost is not a design constraint here. Wall clock is not either, now: the full
23 × 13 run is minutes, not hours.
