---
title: Subtitle Studio
emoji: 🎬
colorFrom: emerald
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# Subtitle Studio v2 — Transcription & Captions (MG TOOLS Engine)

A clean, fast **Transcription & Captions** studio powered by the exact **MG TOOLS** Whisper engine (`Tara` + `Hinglish-Apex`) and fixed **libass/FFmpeg** subtitle renderer.

Works **100% offline on Windows** (using the Release installer + model zips) AND **online on Hugging Face Spaces / Docker**.

## Windows Offline Install (3 Files from Releases)
1. Go to the [**Releases**](../../releases) page of this repository.
2. Download these **3 files into ONE folder** (e.g. `Downloads\SubtitleStudio\`):
   - `SubtitleStudio-Setup.exe`
   - `tara-model.zip` *(~1.45 GB — Hindi/Hinglish mixed-code + English)*
   - `apex-model.zip` *(~781 MB — Native Roman Hinglish)*
3. Double-click **`SubtitleStudio-Setup.exe`** — it installs the app and **automatically extracts both models** into `%LOCALAPPDATA%\Programs\SubtitleStudio\models\asr\`!
4. Open **Subtitle Studio** from the Desktop shortcut — 100% offline, no internet needed.

## Features
- **Transcription**
  - **Tara** (`<|mixedcode|>`) for accurate Hindi + English mixed speech & English
  - **Hinglish-Apex** for native Roman-script Hinglish (no fake transliteration)
  - Clean FFmpeg 16 kHz `f32le` decoding, smart VAD, hallucination & EOF ghost-word filtering
  - Word-level confidence highlights (yellow marks on unsure words)
  - Inline Edit Text, Find & Replace, **Text / YouTube 16:9 / Reel 9:16** tabs
  - Export **SRT**, **VTT**, or **TXT**
- **Captions**
  - 12 creator templates (`Spotlight`, `Classic Bold`, `Lime Pop`, `Karaoke Sweep`, `Word Box`, `Black Box`, `Punch`, `Bounce In`, `Typewriter`, `Neon Glow`, `Keyword Gold`, `Cinema`)
  - Live drag-to-place positioning over 9:16, 16:9 & 1:1 videos
  - Fixed single-backslash ASS export so outlines, boxes, karaoke sweeps, highlights, and pop animations burn into MP4 accurately
  - Works with Devanagari + Latin text

## Environment Variables (Online / Docker)
- `TARA_MODEL_ID` / `APEX_MODEL_ID` — optional Hugging Face CTranslate2 model repo IDs for online use
- `DEFAULT_WHISPER_MODEL` (default `large-v3-turbo`) — fallback model when Tara/Apex are not installed locally
- `WHISPER_DEVICE` (`auto`, `cpu`, or `cuda`)
- `SARVAM_API_KEY` — optional paid Sarvam Saaras v4 API engine
- `MAX_UPLOAD_MB` (default `1024`)
