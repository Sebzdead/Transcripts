# Context: Conference Subtitle Pipeline

Ubiquitous language for the batch subtitle pipeline. Glossary only — no
implementation detail, no spec content. See `subtitle-pipeline-spec.md` for the
design and `docs/adr/` for decisions.

## Corpus

### Session
A raw, unedited room recording, 4–11 hours long. Contains a Leadoff, discussion
from the floor, and a summing-up, interleaved with translation pauses. Lives in
`Main Room/` or `Side Rooms/` alongside a `.xml` edit project.

A Session is **never** pipeline input.

### Finished Cut
A Session after translation pauses have been spliced out and the edit exported.
Roughly half the runtime of its Session. Lives in `Finished/`.

The Finished Cut is the **only** legitimate pipeline input, and the unit of
publication: one Finished Cut becomes one YouTube video carrying fourteen
subtitle tracks. It is never subdivided — if a Session needs to become several
published videos, the split happens in the edit, upstream of `Finished/`.

Compare **Session**, which is the same content before splicing. The two are
routinely confused because they share a name (`building_the_rci.mp4` is a
Session; `Build The RCI.mp4` is its Finished Cut) — the folder is what
distinguishes them, not the filename.

### Talk
One speaker's contribution within a Session: a Leadoff, a floor contribution, or
a summing-up. Talks are **not** separately published or separately tracked; the
term exists only to describe content. The spec's "26 recorded talks" means
Finished Cuts, not Talks in this sense.

### Leadoff
The prepared opening address of a Session, and by extension the speaker's
written notes for it.

### Leadoff Document
The written script or bullet notes a speaker prepared for their Leadoff — `.docx`,
`.pdf` or `.txt`, held in `Recordings/<name>/`.

A Leadoff Document is **not** a transcript and is never aligned to audio: the
speaker departs from it freely. Its only role is as a source of Glossary Terms —
it is the highest-density available source of the proper nouns, organisation
names and theoretical vocabulary that ASR mangles.

A Leadoff Document may exist for a Session that has no recording, and a Session
may have no Leadoff Document. The correspondence is partial in both directions.

## Language

### Source Language
English. The only language transcribed, and the only language translated *from*.

### Target Language
One of thirteen languages translated *into*. Distinct from Source Language even
where a code appears in both lists.

### Interpreted Contribution
A floor contribution delivered in Spanish and rendered into English by an
interpreter on mic, sentence by sentence, both retained in the Finished Cut.

Measured on the pilot, this is what the archive's non-English audio actually is:
one speaker, one contiguous seventeen-minute stretch, alternating a Spanish
sentence with its English rendering. It is **not** faint bleed under a floor mic,
and it is not scattered.

Its defining property is that the Spanish is **redundant**: the English rendering
of every sentence follows immediately. Dropping the Spanish therefore loses no
content, which is what makes discarding it the right default rather than a
regrettable compromise.

The Spanish and English alternate at *sentence* granularity, so they cannot be
separated by finding a time range -- only by a per-word language label. This is
the entire reason the pipeline transcribes with a model that provides one.

Compare **Translation Pause**, which is removed upstream in the edit and never
reaches the pipeline at all.

### Word Language
The language label the ASR model attaches to each individual word.

The only reliable signal distinguishing Spanish from English in this archive.
Two alternatives were measured and rejected: a bilingual language pack reports
the *pack's* name for every word rather than a detection, and word confidence
does not separate the two at all -- Spanish transcribed by an English-only model
scores 0.970 against 0.990 for genuine English.

A **Sentence** inherits its language from its words and is never mixed: a change
of Word Language forces a sentence boundary.

### Translation Pause
The gap a speaker leaves for consecutive interpretation. Removed during splicing;
by definition absent from a Finished Cut.

## Codes

Three code systems disagree and none is authoritative. Every code is stored
explicitly; none is ever inferred from another.

### Internal Code
The pipeline's own identifier for a language (`cmn` for Mandarin). The primary
key for a language everywhere inside the system.

### Layout Profile Code
The key into `cue_layout.PROFILES`, governing line width and reading speed. Must
resolve to a profile whose own `code` equals the Internal Code exactly — a
profile reached by fallback is an error, not a default.

### YouTube Tag
The track tag YouTube expects (`zh-Hans`, `pt-BR`). Used for output filenames,
so that a filename can be checked by eye against an upload dialogue. Never used
internally.

### Prompt Name
The natural-language name of the language and its variant as written into the
translation prompt (`Simplified Chinese`, `Portuguese (Brazilian)`). Never a code —
the model needs the script and region named, not an identifier.

## Text

### ASR Text
A sentence exactly as transcribed. Immutable once written.

### Corrected Text
A sentence after the attested Correction Rules have been applied to its ASR Text.
Machine-produced and recomputed from scratch on every run, so withdrawing a rule
reverts the sentence. Absent where no rule fired.

### Edited Text
A human correction to a sentence. Absent by default — most sentences pass the
review gate untouched.

### Effective Text
The text every stage after S2b actually uses: **Edited Text, else Corrected Text,
else ASR Text**. Named because the precedence is resolved in one place
(`db.effective_text`); a stage that reads `asr_text` directly would translate the
uncorrected sentence and nothing would fail.

### Correction Rule
A `wrong → right` pair repairing a mangling that was *observed in a transcript*,
never one imagined in advance. Carries a scope: a rule may be confined to a
single Talk when the wrong form is a real word in another — "Leibniz" is
Liebknecht in the social-democracy talk and the actual Leibniz in the
Enlightenment one.

### Glossary Term
An English term whose translation is fixed by editorial decision rather than left
to the model.

### Rendering
The agreed translation of a Glossary Term into one Target Language. Absence of a
Rendering in a translated sentence whose source contained the Term is a
terminology failure, not a quality judgement — it is the only automated quality
signal available across languages nobody on the team reads.

### Sounds-Like
A phonetic spelling of a Glossary Term supplied to ASR to stop it mangling the
term. A distinct concern from Rendering, which concerns translation output;
conflating the two is a known source of confusion.

Under Melia 1 a Sounds-Like reaches nothing: the model rejects `additional_vocab`
outright. It is kept for the `language: "en"` path and because it records how a
term is pronounced, but the mangling it was meant to prevent is now repaired
afterwards by a Correction Rule instead. Sounds-Like acts on the way *in*, a
Correction Rule on the way *out*.
