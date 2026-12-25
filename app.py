import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

import imageio_ffmpeg
import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

import mg_captions
import mg_transcribe

APP_VERSION = "2.0.0"
ROOT = Path(__file__).parent
TMP = Path(tempfile.gettempdir()) / "subtitle-studio"
TMP.mkdir(exist_ok=True)
app = FastAPI(title="Subtitle Studio")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

_models = OrderedDict()
_models_lock = threading.RLock()
MAX_CACHED_MODELS = int(os.getenv("MAX_CACHED_MODELS", "2"))

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024
UPLOAD_CHUNK = 1024 * 1024

RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))
_request_log = defaultdict(deque)


async def save_upload_limited(upload: UploadFile, dest: Path, max_bytes: int = MAX_UPLOAD_BYTES):
    total = 0
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    413,
                    f"File is too large. Maximum allowed size is {max_bytes // (1024 * 1024)} MB.",
                )
            out.write(chunk)
    await upload.seek(0)
    return total


def enforce_rate_limit(request: Request):
    # Skip rate limiting for localhost desktop usage
    host = request.client.host if request.client else ""
    if host in {"127.0.0.1", "::1", "localhost"} and not request.headers.get("x-forwarded-for"):
        return
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (host or "unknown")
    now = time.monotonic()
    log = _request_log[client_ip]
    while log and now - log[0] > RATE_LIMIT_WINDOW_SECONDS:
        log.popleft()
    if len(log) >= RATE_LIMIT_MAX:
        raise HTTPException(
            429,
            f"Too many requests. Limit is {RATE_LIMIT_MAX} per "
            f"{RATE_LIMIT_WINDOW_SECONDS // 60} minutes - please wait and try again.",
        )
    log.append(now)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    info = mg_transcribe.model_availability()
    return {
        "version": APP_VERSION,
        "models": info,
        "templates": mg_captions.template_list(),
        "sarvam_configured": bool(os.getenv("SARVAM_API_KEY")),
        "fonts_bundled": mg_captions.FONTS_DIR.is_dir() and any(mg_captions.FONTS_DIR.glob("*.ttf")),
    }


def get_model(model_target: str):
    """Load and LRU-cache a faster-whisper / CTranslate2 model."""
    with _models_lock:
        if model_target in _models:
            _models.move_to_end(model_target)
            return _models[model_target]

        while len(_models) >= MAX_CACHED_MODELS:
            _models.popitem(last=False)

        cpu_threads = max(1, min(os.cpu_count() or 2, 8))
        device_pref = os.getenv("WHISPER_DEVICE", "auto").lower()

        if device_pref in {"cuda", "auto"}:
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0:
                    model = WhisperModel(model_target, device="cuda", compute_type="int8_float16")
                    _models[model_target] = model
                    return model
            except Exception:
                if device_pref == "cuda":
                    raise

        model = WhisperModel(
            model_target,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=1,
        )
        _models[model_target] = model
        return model


def romanize_devanagari(text: str) -> str:
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate

        result = transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
        result = result.replace(".N", "n").replace("M", "n")
        result = result.replace("RRi", "ri").replace("R^i", "ri")
        result = result.replace("A", "aa").replace("I", "ee").replace("U", "oo")
        result = result.replace("~N", "n").replace("~n", "n")
        result = result.replace("Ch", "chh").replace("chh", "chh")
        return result
    except Exception:
        return text


def translate_text(text: str, target: str, source_language: str) -> str:
    if target == "original" or not text:
        return text
    has_devanagari = any(0x0900 <= ord(ch) <= 0x097F for ch in text)
    has_urdu_script = any(0x0600 <= ord(ch) <= 0x06FF for ch in text)
    if target == "hindi" and source_language == "hi" and has_devanagari:
        return text
    if target == "hinglish" and source_language == "hi" and has_devanagari:
        return romanize_devanagari(text)
    if target == "english" and not (has_devanagari or has_urdu_script):
        return text
    if target == "hindi" and source_language == "hi" and not has_urdu_script:
        return text
    try:
        from deep_translator import GoogleTranslator

        dest = "en" if target == "english" else "hi"
        translated = GoogleTranslator(source="auto", target=dest).translate(text)
        return romanize_devanagari(translated) if target == "hinglish" else translated
    except Exception:
        return text


def _build_initial_prompt(language: str, output: str, punctuation: str, vocabulary: str) -> str | None:
    parts = []
    if output == "english":
        parts.append("Translate the speech into clear, natural English.")
    elif language == "hi":
        parts.append("यह स्वाभाविक बोलचाल की हिंदी है। हिंदी शब्दों को देवनागरी में लिखें और अंग्रेज़ी शब्दों को अनावश्यक रूप से हिंदी में न बदलें।")
    elif language == "en":
        parts.append("Transcribe clearly with natural English punctuation.")
    if punctuation.lower() != "true":
        parts.append("Use minimal punctuation; preserve the spoken words.")
    vocab = (vocabulary or "").strip()
    if vocab:
        parts.append("Names and domain vocabulary (use these spellings when heard): " + vocab[:800])
    return " ".join(parts) or None


@app.post("/api/transcribe")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("auto"),
    output: str = Form("original"),
    model_size: str = Form("auto"),
    punctuation: str = Form("true"),
    quality_mode: str = Form("accurate"),
    vocabulary: str = Form(""),
    word_timestamps: str = Form("true"),
    engine: str = Form("local"),
    max_words: int = Form(5),
):
    enforce_rate_limit(request)
    allowed = {".mp3", ".mp4", ".wav", ".m4a", ".mov", ".mkv", ".webm", ".aac", ".flac", ".ogg", ".avi"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, "Unsupported media format.")
    if output not in {"original", "hindi", "hinglish", "english"}:
        output = "original"
    allowed_models = {"auto", "base", "small", "medium", "large-v3", "large-v3-turbo", "tara", "hinglish-apex"}
    if model_size not in allowed_models:
        model_size = "auto"
    quality_mode = quality_mode if quality_mode in {"fast", "balanced", "accurate"} else "accurate"
    max_words = max(1, min(int(max_words), 10))

    tmp_path = TMP / (next(tempfile._get_candidate_names()) + suffix)
    try:
        await save_upload_limited(file, tmp_path)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        if engine == "sarvam":
            api_key = os.getenv("SARVAM_API_KEY")
            if not api_key:
                raise HTTPException(400, "Sarvam engine selected but SARVAM_API_KEY is missing on the server.")
            probe = subprocess.run([ffmpeg, "-i", str(tmp_path)], capture_output=True, text=True, timeout=30)
            match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr or "")
            if not match:
                raise HTTPException(400, "Could not read media duration.")
            duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
            lang_code = {"hi": "hi-IN", "en": "en-IN", "mr": "mr-IN", "ur": "ur-IN"}.get(language, "unknown")
            mode = (
                "translate" if output == "english"
                else ("translit" if output == "hinglish" else ("codemix" if output == "original" else "transcribe"))
            )
            rows = []
            for offset in range(0, max(1, int(duration) + 1), 25):
                wav = TMP / (next(tempfile._get_candidate_names()) + ".wav")
                try:
                    conv = subprocess.run(
                        [ffmpeg, "-y", "-ss", str(offset), "-t", "25", "-i", str(tmp_path),
                         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                        capture_output=True, text=True, timeout=120,
                    )
                    if conv.returncode or not wav.exists() or wav.stat().st_size < 1000:
                        continue
                    with wav.open("rb") as audio_file:
                        data = {"model": "saaras:v4", "language_code": lang_code, "mode": mode, "with_timestamps": "true"}
                        terms = [x.strip() for x in (vocabulary or "").split(",") if x.strip()][:50]
                        if terms:
                            data["keyterms"] = json.dumps(terms)
                        resp = requests.post(
                            "https://api.sarvam.ai/speech-to-text",
                            headers={"api-subscription-key": api_key},
                            files={"file": (wav.name, audio_file, "audio/wav")},
                            data=data, timeout=90,
                        )
                    if not resp.ok:
                        raise RuntimeError(f"Sarvam API {resp.status_code}: {resp.text[:400]}")
                    result = resp.json()
                    stamps = result.get("timestamps") or {}
                    phrases = stamps.get("words") or []
                    starts = stamps.get("start_time_seconds") or []
                    ends = stamps.get("end_time_seconds") or []
                    if phrases and len(phrases) == len(starts) == len(ends):
                        for phrase, st, en in zip(phrases, starts, ends):
                            if str(phrase).strip():
                                rows.append({
                                    "id": len(rows) + 1,
                                    "start": round(offset + float(st), 3),
                                    "end": round(offset + float(en), 3),
                                    "text": str(phrase).strip(),
                                    "words": [],
                                })
                    elif result.get("transcript", "").strip():
                        rows.append({
                            "id": len(rows) + 1,
                            "start": float(offset),
                            "end": min(duration, offset + 25),
                            "text": result["transcript"].strip(),
                            "words": [],
                        })
                finally:
                    wav.unlink(missing_ok=True)
            if not rows:
                raise RuntimeError("Sarvam returned no transcript.")
            detected = language if language != "auto" else "hi"
            if output in {"english", "hindi", "hinglish"}:
                for row in rows:
                    row["text"] = translate_text(row["text"], output, detected)
            caption_rows = mg_captions.split_caption_rows(rows, max_words=max_words)
            return {
                "language": detected,
                "language_probability": None,
                "segments": caption_rows,
                "raw_segments": rows,
                "model_used": "sarvam-saaras-v4",
                "message": "Sarvam transcription complete",
                "engine": "sarvam",
            }

        target, model_kind, is_apex, is_tara = mg_transcribe.resolve_model_target(
            model_size, output, language
        )
        prompt = _build_initial_prompt(language, output, punctuation, vocabulary)

        def run_local():
            audio = mg_transcribe.load_audio_16k(ffmpeg, tmp_path)
            model = get_model(target)
            return mg_transcribe.transcribe_audio(
                model,
                audio,
                model_kind=model_kind,
                is_apex=is_apex,
                is_tara=is_tara,
                language=language,
                output=output,
                quality_mode=quality_mode,
                word_timestamps=word_timestamps.lower() == "true",
                initial_prompt=prompt,
                convert_fn=translate_text,
                romanize_fn=romanize_devanagari,
            )

        res = await run_in_threadpool(run_local)
        caption_rows = mg_captions.split_caption_rows(res["segments"], max_words=max_words)
        if not caption_rows:
            raise HTTPException(
                422,
                "No speech was detected. Try another audio file or select the spoken language manually.",
            )
        return {
            "language": res["language"],
            "language_probability": res["language_probability"],
            "segments": caption_rows,
            "raw_segments": res["segments"],
            "model_used": res["model_used"],
            "native_hinglish": res["native_hinglish"],
            "mixed_code": res["mixed_code"],
            "message": "Transcription complete",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {type(e).__name__}: {e}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


@app.post("/api/captions/regroup")
async def regroup_captions(
    captions: str = Form(...),
    max_words: int = Form(5),
    max_chars: int = Form(42),
):
    """Regroup existing transcript/captions cleanly (e.g. YouTube 16:9 vs Reel 9:16)."""
    try:
        rows = json.loads(captions)
        if not isinstance(rows, list):
            raise ValueError("Invalid captions list")
    except Exception as exc:
        raise HTTPException(400, "Invalid caption data.") from exc
    grouped = mg_captions.split_caption_rows(rows, max_words=max_words, max_chars=max_chars)
    return {"segments": grouped}


@app.post("/api/export/subtitle")
async def export_subtitle(
    captions: str = Form(...),
    fmt: str = Form("srt"),
    include_timestamps: str = Form("false"),
):
    try:
        rows = json.loads(captions)
        if not isinstance(rows, list) or not rows:
            raise ValueError("No captions to export.")
    except Exception as exc:
        raise HTTPException(400, "Invalid caption data.") from exc

    fmt = (fmt or "srt").lower()
    if fmt == "vtt":
        content = mg_captions.render_vtt(rows)
        media, ext = "text/vtt", "vtt"
    elif fmt == "txt":
        content = mg_captions.render_txt(rows, include_timestamps=include_timestamps.lower() == "true")
        media, ext = "text/plain", "txt"
    else:
        content = mg_captions.render_srt(rows)
        media, ext = "application/x-subrip", "srt"
    return PlainTextResponse(
        content,
        media_type=f"{media}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="SubtitleStudio.{ext}"'},
    )


@app.post("/api/export/mp4")
async def export_mp4(
    request: Request,
    file: UploadFile = File(...),
    captions: str = Form(...),
    template: str = Form("spotlight"),
    caption_mode: str = Form("auto"),
    font_size: int = Form(28),
    position_x: float = Form(50),
    position_y: float = Form(82),
    text_color: str = Form("#ffffff"),
    accent_color: str = Form(""),
    font_name: str = Form("auto"),
    preview_height: float = Form(0),
):
    enforce_rate_limit(request)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
        raise HTTPException(400, "Upload a video file for MP4 export.")
    try:
        rows = json.loads(captions)
        if not isinstance(rows, list) or not rows:
            raise ValueError("No captions to export.")
    except Exception as exc:
        raise HTTPException(400, "Invalid caption data.") from exc

    job = Path(tempfile.mkdtemp(prefix="subtitle-export-"))
    source = job / ("source" + suffix)
    output = job / "SubtitleStudio-captioned.mp4"
    ass = job / "captions.ass"
    try:
        await save_upload_limited(file, source)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        probe = subprocess.run([ffmpeg, "-i", str(source)], capture_output=True, text=True, timeout=30)
        probe_text = (probe.stderr or "") + (probe.stdout or "")
        dimensions = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", probe_text)
        width, height = (int(dimensions.group(1)), int(dimensions.group(2))) if dimensions else (1920, 1080)

        ass_content = mg_captions.build_ass(
            rows,
            width=width,
            height=height,
            template=template,
            caption_mode=caption_mode,
            font_size=font_size,
            preview_height=preview_height,
            position_x=position_x,
            position_y=position_y,
            text_color=text_color,
            accent_color=accent_color.strip() or None,
            font_name=font_name,
        )
        ass.write_text(ass_content, encoding="utf-8-sig")

        cmd = [
            ffmpeg, "-y", "-i", str(source),
            "-vf", mg_captions.ass_filter_arg("captions.ass"),
            "-c:v", "libx264", "-preset", "faster", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(output),
        ]
        proc = await run_in_threadpool(
            subprocess.run, cmd, cwd=str(job), capture_output=True, text=True, timeout=3600
        )
        if proc.returncode or not output.exists():
            raise RuntimeError((proc.stderr or "FFmpeg render failed")[-1800:])
        return FileResponse(
            output,
            media_type="video/mp4",
            filename="SubtitleStudio-captioned.mp4",
            background=BackgroundTask(shutil.rmtree, job, ignore_errors=True),
        )
    except HTTPException:
        shutil.rmtree(job, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(500, f"MP4 export failed: {exc}") from exc
