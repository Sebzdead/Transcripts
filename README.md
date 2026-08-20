# 🎬 Batch Subtitle Pipeline — User Guide

Welcome! This automated pipeline takes finished audio/video recordings of conference talks and converts them into **14 subtitle tracks** (`.srt` files) ready to upload to YouTube: **1 reviewed English source track** and **13 high-quality AI translations**.

Designed for ease of use, the pipeline keeps humans in control where it matters most (editing the English transcript) while automating speech-to-text, sentence timing, AI translation, and subtitle formatting.

---

## 🧭 How the Pipeline Works

```
   ┌─────────────────┐
   │ 1. Finished Cut │  (Video file in ../Finished/)
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │    2. Ingest    │  Extracts clean audio (WAV)
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │ 3. Transcribe   │  AI speech recognition via Speechmatics
   └────────┬────────┘  (automatically filters out Spanish interpreter speech)
            │
            ▼
   ┌─────────────────┐
   │   4. Segment    │  Groups words into natural, timed sentences
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │   5. Correct    │  Repairs known ASR garbles (corrections.tsv)
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │  6. Export MD   │  Generates transcript.md for editing
   └────────┬────────┘
            │
       🧑‍💻  HUMAN REVIEW GATE (You edit the markdown file)
            │
            ▼
   ┌─────────────────┐
   │   7. Approve    │  Locks English & unblocks translation
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │  8. Translate   │  AI translation via DeepSeek (13 languages)
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │    9. Verify    │  Checks mandatory glossary terms & names
   └────────┬────────┘
            │
            ▼
   ┌─────────────────┐
   │10. Emit Subtitles│ Lays out timing & generates 14 .srt files
   └─────────────────┘
```

---

## 🌐 Supported Languages (14 Total)

The pipeline produces 14 subtitle files per talk:

| Language | YouTube Subtitle Tag | Language Code |
| :--- | :--- | :--- |
| **English** *(Source)* | `en.srt` | `en` |
| **Spanish** | `es.srt` | `es` |
| **French** | `fr.srt` | `fr` |
| **German** | `de.srt` | `de` |
| **Italian** | `it.srt` | `it` |
| **Portuguese (Brazilian)** | `pt-BR.srt` | `pt` |
| **Mandarin (Simplified)** | `zh-Hans.srt` | `cmn` |
| **Hindi** | `hi.srt` | `hi` |
| **Indonesian** | `id.srt` | `id` |
| **Russian** | `ru.srt` | `ru` |
| **Turkish** | `tr.srt` | `tr` |
| **Arabic** | `ar.srt` | `ar` |
| **Bengali** | `bn.srt` | `bn` |
| **Urdu** | `ur.srt` | `ur` |

---

## 🛠️ Prerequisites & Initial Setup

### 1. Requirements
- **Python 3.12** or higher installed.
- **FFmpeg** installed (used for processing audio from video files).

### 2. Environment Configuration (`.env`)
The pipeline requires API keys for transcription and translation. 

1. Copy `.env.example` to create a new file named `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and fill in your API keys:
   ```bash
   TRANSLATE_API_KEY=sk-your-deepseek-api-key
   SPEECHMATICS_API_KEY=your-speechmatics-api-key
   ```
3. Load your environment variables in your terminal session before running pipeline commands:
   ```bash
   set -a; source .env; set +a
   ```

---

## 🚀 Quick-Start Guide: Step-by-Step

### Step 1: Add a Talk to `talks.toml`
Open `talks.toml` and define the video you want to process. Each entry needs a **slug** (a simple identifier), a **title**, and the **path to the finished video file**:

```toml
[[talk]]
slug    = "multipolarity"
title   = "Multipolarity"
source  = "../Finished/Multipolarity.mp4"
leadoff = "Recordings/Multipolarity/Multi-polarity lead off 2026.md"
```

> ⚠️ **Important:** Only use final, fully-edited videos from `../Finished/`. Re-editing a video after starting the pipeline will break subtitle timing!

---

### Step 2: Ingest the Video
Extracts 16kHz mono audio from the finished video into the working directory:
```bash
python -m pipeline.ingest --slug multipolarity
```

---

### Step 3: Transcribe with AI (Speechmatics)
Transcribes the speech into English words with millisecond timestamps:
```bash
python -m pipeline.asr --slug multipolarity
```
*Note: The transcription model automatically detects and excludes non-English interpreter audio.*

---

### Step 4: Segment into Sentences
Groups transcribed words into natural, timed sentences:
```bash
python -m pipeline.segment --slug multipolarity
```

---

### Step 5: Export for Human Review 🧑‍💻
Export the English transcript into a readable Markdown document (`transcript.md`):
```bash
python -m pipeline.transcript export --slug multipolarity
```
This generates a file at:
`out/multipolarity/transcript.md`

---

### Step 6: Review and Edit the English Transcript

Open `out/multipolarity/transcript.md` in any text editor (VS Code, Typora, Obsidian, or TextEdit).

#### What to look for during review:
1. **Fix misheard names or terms**: E.g., replace misheard speaker surnames or technical terms with correct spellings.
2. **Delete unwanted sections**: If there are Spanish consecutive interpretation gaps or accidental background noise captured in the text, simply delete those lines or sections.
3. **Save your edits**: Save `transcript.md`.

To test your edits before approving:
```bash
python -m pipeline.transcript import --slug multipolarity --dry-run
```

---

### Step 7: Approve the Transcript
Once you are happy with the English transcript, run `approve`:
```bash
python -m pipeline.transcript approve --slug multipolarity
```
> **What this does:**
> - Saves your edits to the pipeline database.
> - Locks the English transcript so translations will be 100% consistent.
> - Exports the clean `out/multipolarity/transcript.en.txt`.
> - Unblocks the translation stage.

---

### Step 8: Translate into 13 Languages 🌍
Runs automated, context-aware AI translation across all target languages:
```bash
python -m pipeline.translate --slug multipolarity
```

---

### Step 9: Verify Terminology
Checks that key glossary terms and proper nouns were rendered accurately in all target languages:
```bash
python -m pipeline.verify --slug multipolarity
```

---

### Step 10: Generate Subtitle Files (`.srt`)
Applies custom subtitle layout profiles (character limits per line, reading speeds) and emits all 14 subtitle files:
```bash
python -m pipeline.emit --slug multipolarity
```

🎉 **Done!** Your subtitle files are ready in:
`out/multipolarity/`

```
out/multipolarity/
├── en.srt       (English)
├── es.srt       (Spanish)
├── fr.srt       (French)
├── de.srt       (German)
├── it.srt       (Italian)
├── pt-BR.srt    (Portuguese)
├── zh-Hans.srt (Mandarin)
├── hi.srt       (Hindi)
├── id.srt       (Indonesian)
├── ru.srt       (Russian)
├── tr.srt       (Turkish)
├── ar.srt       (Arabic)
├── bn.srt       (Bengali)
└── ur.srt       (Urdu)
```

---

## 📚 Managing the Glossary (`glossary.tsv`)

The pipeline includes a custom glossary file (`glossary.tsv`) containing preferred translations for technical, historical, and organization-specific terms across all languages.

- If a word or name is frequently mistranslated, add it to `glossary.tsv`.
- Any updates to `glossary.tsv` automatically participate in translation verification.

---

## ❓ Frequently Asked Questions & Troubleshooting

#### Q: Can I run all talks at once?
Yes! Omit `--slug` from any command to process all talks listed in `talks.toml`:
```bash
python -m pipeline.ingest
python -m pipeline.asr
python -m pipeline.segment
```

#### Q: What if I notice a mistake in the English after translating?
Edit `out/<slug>/transcript.md` and re-run `python -m pipeline.transcript approve --slug <slug>`. The system will automatically detect which sentences changed and update only the necessary translations without wasting API calls.

#### Q: Where are files stored?
- `archive.db`: SQLite database storing all transcripts, timestamps, and translation states.
- `work/`: Intermediate extracted audio files (WAV/FLAC).
- `raw/`: Unmodified raw AI responses from Speechmatics.
- `out/`: Final English transcripts, Markdown review files, and exported `.srt` subtitle files.

---

## 💡 Key Design Rules (For Operators)
1. **Never edit `.srt` files directly.** Always edit `transcript.md` and let `emit` build the SRT files so timing, layout, and character limits are preserved automatically.
2. **Never re-edit a video file after ingest.** Re-editing the audio track invalidates all timestamps across all 14 subtitle tracks!
