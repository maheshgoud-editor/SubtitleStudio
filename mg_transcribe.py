"""Offline & online Whisper transcription engine ported from MG TOOLS.

Features:
- Decodes any media to 16 kHz mono float32 PCM via FFmpeg (no PyAV flakiness).
- Auto-detects Tara (Whisper large-v3 fine-tuned Hindi/Hinglish/English with
  `<|mixedcode|>` token injection) and Hinglish-Apex (native Roman Hinglish)
  from:
    1. `<app_dir>/models/asr/{tara,apex}` (installed by SubtitleStudio-Setup.exe)
    2. `<cwd>/models/asr/{tara,apex}`
    3. `%LOCALAPPDATA%/Programs/MG TOOLS/_internal/models/asr/{tara,apex}`
    4. `TARA_MODEL_ID` / `APEX_MODEL_ID` environment variables (online HF repos)
    5. Standard faster-whisper models fallback (`large-v3-turbo`, `medium`, etc.)
- Exact MG TOOLS decoding settings (beam_size, temperature=0.0,
  condition_on_previous_text=False, VAD 700ms/300ms).
- Exact MG TOOLS hallucination/junk filtering (no_speech_prob, avg_logprob,
  compression_ratio, replacement char, "nan", and EOF ghost words).
- Word-level confidence `p` + smart `_lines` sentence/pause/comma grouping.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ENDS = (".", "?", "!", "।", "॥")
_tokenizer_lock = threading.Lock()
_mixed_state = threading.local()


def _candidate_asr_dirs() -> list[Path]:
    """Return all candidate directories that might hold `tara/` and `apex/`."""
    dirs: list[Path] = []
    env_dir = os.getenv("MG_ASR_MODELS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))

    # 1. Beside the packaged executable (installed by SubtitleStudio-Setup.exe)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        dirs.append(exe_dir / "models" / "asr")
        dirs.append(exe_dir / "_internal" / "models" / "asr")

    # 2. Project / working directory
    here = Path(__file__).resolve().parent
    dirs.append(here / "models" / "asr")
    dirs.append(Path.cwd() / "models" / "asr")

    # 3. Existing MG TOOLS install on the same PC (convenient zero-copy reuse)
    local_app = os.getenv("LOCALAPPDATA", "")
    if local_app:
        dirs.append(
            Path(local_app) / "Programs" / "MG TOOLS" / "_internal" / "models" / "asr"
        )

    # Deduplicate while preserving priority order
    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _find_local_model(name: str) -> Optional[Path]:
    for base in _candidate_asr_dirs():
        candidate = base / name
        if (candidate / "model.bin").is_file():
            return candidate
    return None


def model_availability() -> dict:
    """Report which specialized models are available locally or via env vars."""
    local_tara = _find_local_model("tara")
    local_apex = _find_local_model("apex")
    env_tara = os.getenv("TARA_MODEL_ID", "").strip()
    env_apex = os.getenv("APEX_MODEL_ID", "").strip()
    gpu = False
    try:
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    return {
        "tara_local": bool(local_tara),
        "apex_local": bool(local_apex),
        "tara_path": str(local_tara) if local_tara else (env_tara or None),
        "apex_path": str(local_apex) if local_apex else (env_apex or None),
        "gpu_available": gpu,
        "offline_ready": bool(local_tara or local_apex),
    }


def patch_mixedcode_tokenizer():
    """Patch faster_whisper Tokenizer.sot_sequence to support Tara's <|mixedcode|> token.

    Safe no-op when the loaded model's tokenizer does not include `<|mixedcode|>`.
    """
    sys.modules.setdefault("av", types.ModuleType("av"))
    from faster_whisper import tokenizer as fwt

    with _tokenizer_lock:
        if getattr(fwt.Tokenizer, "_mg_patched", False):
            return fwt
        orig = fwt.Tokenizer.sot_sequence

        def sot_sequence(self):
            seq = list(orig.fget(self))
            mc = self.tokenizer.token_to_id("<|mixedcode|>")
            want_mixed = getattr(_mixed_state, "enabled", False)
            if want_mixed and mc is not None and self.language is not None:
                seq.insert(2, mc)
            return seq

        fwt.Tokenizer.sot_sequence = property(sot_sequence)
        fwt.Tokenizer._mg_patched = True
        return fwt


def set_mixedcode(enabled: bool) -> None:
    """Thread-local toggle for Tara's `<|mixedcode|>` decoding token."""
    _mixed_state.enabled = bool(enabled)


def resolve_model_target(requested_size: str, output_mode: str, language: str):
    """Pick the best available model identifier and metadata.

    Returns `(model_target, model_kind, is_apex, is_tara)`.
    """
    local_tara = _find_local_model("tara")
    local_apex = _find_local_model("apex")
    env_tara = os.getenv("TARA_MODEL_ID", "").strip()
    env_apex = os.getenv("APEX_MODEL_ID", "").strip()

    wants_hinglish = (
        output_mode == "hinglish" or requested_size == "hinglish-apex"
    )
    if wants_hinglish and output_mode != "english":
        if local_apex:
            return str(local_apex), "apex", True, False
        if env_apex:
            return env_apex, "apex", True, False

    if requested_size in ("auto", "tara") or (
        requested_size == "large-v3" and language in ("auto", "hi")
    ):
        if local_tara:
            return str(local_tara), "tara", False, True
        if env_tara:
            return env_tara, "tara", False, True

    fallback = requested_size
    if fallback in ("auto", "tara", "hinglish-apex"):
        fallback = os.getenv("DEFAULT_WHISPER_MODEL", "large-v3-turbo")
    if fallback not in {"base", "small", "medium", "large-v3", "large-v3-turbo"}:
        fallback = "large-v3-turbo"
    return fallback, fallback, False, False


def load_audio_16k(ffmpeg_exe: str, media_path: str | Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 PCM via FFmpeg."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [
        ffmpeg_exe,
        "-v", "error",
        "-nostdin",
        "-i", str(media_path),
        "-map", "0:a:0",
        "-ac", "1",
        "-ar", "16000",
        "-f", "f32le",
        "-",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    raw, err = proc.communicate(timeout=300)
    usable = (len(raw) // 4) * 4
    audio = np.frombuffer(raw[:usable], dtype=np.float32).copy()
    if len(audio) < 1600:
        if proc.returncode == 0:
            raise RuntimeError("This file has no speech track to transcribe.")
        detail = (err or b"").decode("utf-8", errors="replace").strip()[-300:]
        raise RuntimeError(f"Could not read audio from this file. {detail}".strip())
    return audio


def _is_junk_word(word: str) -> bool:
    return word.strip().strip(".,!?;:'\"").lower() == "nan"


def group_words_to_lines(words: list[dict], max_words: int = 22) -> list[dict]:
    """Group word dicts into natural sentence/pause/comma-aware segments."""
    out: list[dict] = []
    cur: list[dict] = []
    total = len(words)
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < total else None
        text = w["text"]
        is_stop = text.endswith(ENDS) and len(cur) >= 4
        is_pause = (
            nxt is not None
            and (nxt["start"] - w["end"]) > 0.55
            and len(cur) >= 5
        )
        if nxt is not None and not is_stop and not is_pause and len(cur) < max_words:
            continue

        cut = len(cur)
        if len(cur) >= max_words and nxt is not None:
            commas = [
                k + 1
                for k in range(8, len(cur) - 1)
                if cur[k]["text"].endswith((",", ";", ":"))
            ]
            if commas:
                cut = commas[-1]

        line, cur = cur[:cut], cur[cut:]
        out.append({
            "s": line[0]["start"],
            "e": line[-1]["end"],
            "text": " ".join(x["text"] for x in line),
            "words": line,
        })

    if cur:
        out.append({
            "s": cur[0]["start"],
            "e": cur[-1]["end"],
            "text": " ".join(x["text"] for x in cur),
            "words": cur,
        })
    return out


def transcribe_audio(
    model,
    audio: np.ndarray,
    *,
    model_kind: str,
    is_apex: bool,
    is_tara: bool,
    language: str = "auto",
    output: str = "original",
    quality_mode: str = "accurate",
    word_timestamps: bool = True,
    initial_prompt: Optional[str] = None,
    convert_fn: Optional[Callable[[str, str, str], str]] = None,
    romanize_fn: Optional[Callable[[str], str]] = None,
) -> dict:
    """Run MG TOOLS transcription logic on a 16 kHz mono float32 waveform."""
    patch_mixedcode_tokenizer()

    task = "translate" if output == "english" and not is_apex else "transcribe"

    if is_apex:
        lang = "en"
        mixed = False
    elif is_tara:
        if language in ("hi", "en"):
            lang = language
            mixed = language == "hi"
        else:
            set_mixedcode(False)
            code, _prob, _all = model.detect_language(audio[:480000])
            lang = "en" if code == "en" else "hi"
            mixed = lang == "hi"
    else:
        lang = None if language == "auto" else language
        mixed = False

    set_mixedcode(mixed)

    beam_map = {"fast": 2, "balanced": 3, "accurate": 5}
    beam_size = beam_map.get(quality_mode, 5)
    if model_kind == "base":
        beam_size = min(beam_size, 2)

    # Fine-tuned Tara / Apex models perform best without synthetic prompts.
    prompt = None if (is_apex or is_tara) else initial_prompt

    options = {
        "language": lang,
        "task": task,
        "beam_size": beam_size,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "without_timestamps": not word_timestamps,
        "word_timestamps": word_timestamps,
        "vad_filter": True,
        "vad_parameters": {
            "min_silence_duration_ms": 700,
            "speech_pad_ms": 300,
        },
    }
    if prompt:
        options["initial_prompt"] = prompt

    try:
        segments, info = model.transcribe(audio, **options)
        dur = max(float(getattr(info, "duration", 0.0) or (len(audio) / 16000.0)), 0.1)
        detected_lang = (
            lang
            if (is_apex or is_tara)
            else (language if language != "auto" else info.language)
        )
        lang_prob = getattr(info, "language_probability", None)

        rows: list[dict] = []
        for seg in segments:
            # Drop low-confidence silence hallucinations and repetitive loops
            if (
                (seg.no_speech_prob > 0.7 and seg.avg_logprob < -1.0)
                or seg.compression_ratio > 2.4
            ):
                continue

            if word_timestamps and seg.words:
                words = []
                for w in seg.words:
                    tok = w.word.strip()
                    if not tok or "\ufffd" in w.word or _is_junk_word(tok):
                        continue
                    ws = round(float(w.start), 3)
                    we = round(max(float(w.end), float(w.start) + 0.05), 3)
                    wp = round(float(w.probability), 3)
                    words.append({"text": tok, "start": ws, "end": we, "p": wp})

                if not words:
                    continue

                # Drop Whisper EOF ghost hallucination (<=2 low-confidence words at very end)
                if (
                    seg.end > dur - 1.5
                    and len(words) <= 2
                    and max(x["p"] for x in words) < 0.5
                ):
                    continue

                # Convert script only when model doesn't already produce it natively
                if (
                    not is_apex
                    and output == "hinglish"
                    and detected_lang == "hi"
                    and romanize_fn
                ):
                    for x in words:
                        x["text"] = romanize_fn(x["text"])
                elif (
                    not is_apex
                    and output in {"hindi", "hinglish", "english"}
                    and convert_fn is not None
                ):
                    raw_line = " ".join(x["text"] for x in words)
                    has_deva = any(0x0900 <= ord(ch) <= 0x097F for ch in raw_line)
                    has_urdu = any(0x0600 <= ord(ch) <= 0x06FF for ch in raw_line)
                    needs_convert = (
                        (output == "english" and (has_deva or has_urdu))
                        or (output == "hindi" and (not has_deva or has_urdu))
                    )
                    if needs_convert:
                        converted_line = convert_fn(raw_line, output, detected_lang)
                        rows.append({
                            "id": len(rows) + 1,
                            "start": round(words[0]["start"], 3),
                            "end": round(max(words[0]["start"] + 0.08, words[-1]["end"]), 3),
                            "text": converted_line,
                            "words": words,
                        })
                        continue

                for line in group_words_to_lines(words):
                    rows.append({
                        "id": len(rows) + 1,
                        "start": round(line["s"], 3),
                        "end": round(max(line["s"] + 0.08, line["e"]), 3),
                        "text": line["text"],
                        "words": line["words"],
                    })
            else:
                text = (seg.text or "").strip()
                if not text or "\ufffd" in text or _is_junk_word(text):
                    continue
                if seg.end > dur - 1.5 and len(text.split()) <= 2 and seg.avg_logprob < -0.7:
                    continue
                if not is_apex and output in {"hindi", "hinglish", "english"} and convert_fn:
                    text = convert_fn(text, output, detected_lang)
                rows.append({
                    "id": len(rows) + 1,
                    "start": round(float(seg.start), 3),
                    "end": round(max(float(seg.start) + 0.08, float(seg.end)), 3),
                    "text": text,
                    "words": [],
                })
    finally:
        set_mixedcode(False)

    label_lang = (
        "hinglish"
        if is_apex
        else (f"{lang}+en" if (is_tara and mixed) else detected_lang)
    )
    return {
        "language": label_lang,
        "language_probability": round(float(lang_prob), 3) if lang_prob is not None else None,
        "segments": rows,
        "model_used": model_kind,
        "native_hinglish": is_apex,
        "mixed_code": mixed,
    }
