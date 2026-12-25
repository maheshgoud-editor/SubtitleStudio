"""Caption grouping, ASS styling, and SRT/VTT/TXT export ported from MG TOOLS.

Fixes SubtitleStudio's critical double-backslash ASS bug (`\\\\bord` -> `\\bord`)
and brings MG TOOLS's template palette, timing smoothing, stop-word emphasis,
and offline-bundled Devanagari/Latin font support.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

PAUSE = 0.35
MIN_SHOW = 0.60
TAIL = 0.25
BRIDGE = 0.50

_DEVA = re.compile(r"[\u0900-\u097F]")
_END = re.compile(r"[.!?।॥]['\"\)\]]*$")
_SOFT = re.compile(r"[,;:–—]['\"\)\]]*$")

_STOP = set(
    """
    a an the and or but if so to of in on at by for with from as is am are was were be been
    it its this that these those i me my we our you your he she they them his her their not
    no yes do does did have has had will would can could just very really then than there here
    what when where who how why all any some one about into out up down over also too
    hai hain ka ki ke ko se mein me main aur ye yeh wo woh to bhi kya ek aap hum tum na nahi
    nhi par tha the thi ho jo is us kar raha rahe rahi hota hoti hote ab bas apne apna apni
    mera meri mere tera teri hamara log
    है हैं का की के को से में और यह वह तो भी क्या एक आप हम ना नहीं कि पर था थे थी हो जो इस उस
    कर रहा रहे रही अब बस
    """.split()
)

ROOT = Path(__file__).resolve().parent
FONTS_DIR = ROOT / "static" / "fonts" / "captions"


def is_deva(text: str) -> bool:
    return bool(_DEVA.search(text or ""))


def _core(word: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]+", "", word or "").lower()


def _is_keyword(word: str) -> bool:
    c = _core(word)
    return len(c) >= 3 and c not in _STOP and not c.isdigit()


def _hex_to_ass(color: str, alpha: float = 1.0) -> str:
    c = (color or "#FFFFFF").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", c):
        c = "FFFFFF"
    r, g, b = c[0:2], c[2:4], c[4:6]
    a = max(0, min(255, round((1.0 - max(0.0, min(1.0, alpha))) * 255)))
    return f"&H{a:02X}{b.upper()}{g.upper()}{r.upper()}"


def _ts_ass(seconds: float) -> str:
    cs = max(0, round(float(seconds) * 100))
    hh, cs = divmod(cs, 360000)
    mm, cs = divmod(cs, 6000)
    ss, cs = divmod(cs, 100)
    return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"


def _ts_plain(seconds: float, sep: str) -> str:
    ms = int(round(max(float(seconds), 0.0) * 1000))
    hh, ms = divmod(ms, 3600000)
    mm, ms = divmod(ms, 60000)
    ss, ms = divmod(ms, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ms:03d}"


def _esc_ass(text: str) -> str:
    return (
        str(text or "")
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def _balance_tail(groups: list[list], max_words: int, min_words: int = 3) -> list[list]:
    if len(groups) < 2 or len(groups[-1]) >= min_words:
        return groups
    start = len(groups) - 1
    for i in range(len(groups) - 2, -1, -1):
        last = groups[i][-1]
        tok = (last.get("text", "") if isinstance(last, dict) else str(last)).strip()
        if _END.search(tok):
            break
        start = i
    suffix = groups[start:]
    if len(suffix) < 2:
        return groups
    items = [w for g in suffix for w in g]
    n = len(suffix)
    if len(items) < n * min_words or len(items) > n * max_words:
        return groups
    base, rem = divmod(len(items), n)
    rebuilt, cur = [], 0
    for i in range(n):
        size = base + (1 if i < rem else 0)
        rebuilt.append(items[cur:cur + size])
        cur += size
    groups[start:] = rebuilt
    return groups


def _smooth_times(rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    for i, r in enumerate(rows):
        nxt_start = rows[i + 1]["start"] if i + 1 < len(rows) else None
        end = max(r["end"], r["start"] + MIN_SHOW)
        if nxt_start is None:
            end = max(end, r["end"] + TAIL)
        else:
            gap = nxt_start - end
            if 0 < gap <= BRIDGE:
                end = nxt_start
            elif gap < 0:
                end = max(r["start"] + 0.08, nxt_start)
        r["end"] = round(end, 3)
    return rows


def split_caption_rows(
    rows: list[dict],
    max_words: int = 5,
    max_chars: int = 42,
) -> list[dict]:
    """Group transcript segments into clean, pause-aware captions."""
    max_words = max(1, min(int(max_words), 10))
    result: list[dict] = []
    for row in rows:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        raw_words = [
            w for w in (row.get("words") or [])
            if str(w.get("text", "")).strip()
        ]
        if raw_words:
            groups: list[list[dict]] = []
            cur: list[dict] = []
            for idx, tok in enumerate(raw_words):
                cur_len = sum(len(str(x["text"])) + 1 for x in cur)
                tok_str = str(tok["text"]).strip()
                if cur:
                    prev_end = float(cur[-1].get("end", 0))
                    tok_start = float(tok.get("start", prev_end))
                    pause_gap = (tok_start - prev_end) >= PAUSE
                else:
                    pause_gap = False
                if cur and (pause_gap or cur_len + len(tok_str) > max_chars or len(cur) >= max_words):
                    if not (len(cur) == 1 and not pause_gap and max_words >= 3 and len(tok_str) <= 10):
                        groups.append(cur)
                        cur = []
                cur.append(tok)
                if _END.search(tok_str) and len(cur) >= min(3, max_words):
                    groups.append(cur)
                    cur = []
                elif _SOFT.search(tok_str) and len(cur) >= max(2, max_words - 1) and idx + 1 < len(raw_words):
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
            if max_words >= 3:
                groups = _balance_tail(groups, max_words)
            for g in groups:
                gs = float(g[0].get("start", row.get("start", 0)))
                ge = float(g[-1].get("end", row.get("end", gs + 1)))
                result.append({
                    "id": len(result) + 1,
                    "start": round(gs, 3),
                    "end": round(max(gs + 0.08, ge), 3),
                    "text": " ".join(str(x["text"]).strip() for x in g),
                    "words": g,
                })
        else:
            parts = text.split()
            if not parts:
                continue
            start_t = float(row.get("start", 0))
            end_t = max(start_t + 0.08, float(row.get("end", start_t + 1)))
            dur = end_t - start_t
            groups_str = [parts[i:i + max_words] for i in range(0, len(parts), max_words)]
            if max_words >= 3:
                groups_str = _balance_tail(groups_str, max_words)
            cursor = 0
            for g in groups_str:
                cs = start_t + dur * cursor / len(parts)
                cursor += len(g)
                ce = start_t + dur * cursor / len(parts)
                result.append({
                    "id": len(result) + 1,
                    "start": round(cs, 3),
                    "end": round(max(cs + 0.08, ce), 3),
                    "text": " ".join(g),
                    "words": [],
                })
    return _smooth_times(result)


# ---------------------------------------------------------------------------
# MG TOOLS caption template library
# ---------------------------------------------------------------------------
TEMPLATES: dict[str, dict] = {
    "spotlight":      {"name": "Spotlight",     "desc": "Big caps, spoken word turns yellow & pops",  "swatch": ["#141414", "#FFFFFF", "#FFE600"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 52, "upper": True,  "bord": 0.16, "shad": 0.07, "shad_op": 0.50, "mode": "pop",       "accent": "#FFE600", "words": 3},
    "classic":        {"name": "Classic Bold",  "desc": "Clean white text with bold black outline",  "swatch": ["#1b1b1b", "#FFFFFF", "#000000"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 44, "upper": False, "bord": 0.15, "shad": 0.06, "shad_op": 0.45, "mode": "static",    "words": 5},
    "lime":           {"name": "Lime Pop",      "desc": "Spoken word lights up neon green",          "swatch": ["#111111", "#FFFFFF", "#39FF5A"], "font": "Poppins Bold",         "deva": "Poppins Bold", "cap": 46, "upper": True,  "bord": 0.15, "shad": 0.06, "shad_op": 0.50, "mode": "highlight", "accent": "#39FF5A", "words": 4},
    "karaoke":        {"name": "Karaoke Sweep", "desc": "Words fill smoothly left to right",         "swatch": ["#101010", "#FFFFFF", "#FFD60A"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 44, "upper": True,  "bord": 0.15, "shad": 0.05, "shad_op": 0.50, "mode": "karaoke",   "accent": "#FFD60A", "words": 4},
    "wordbox":        {"name": "Word Box",      "desc": "Spoken word highlighted on purple tag",     "swatch": ["#151515", "#FFFFFF", "#7B2FF7"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 46, "upper": True,  "bord": 0.14, "shad": 0.05, "shad_op": 0.50, "mode": "highlight", "accent": "#B388FF", "box": True, "box_col": "#1A0D2E", "box_op": 0.72, "words": 3},
    "blackbox":       {"name": "Black Box",     "desc": "Sentence-case white text on soft dark box", "swatch": ["#3a3a3a", "#FFFFFF", "#000000"], "font": "Poppins Bold",         "deva": "Mukta Bold",   "cap": 40, "upper": False, "bord": 0.28, "shad": 0.00, "box": True, "box_col": "#000000", "box_op": 0.70, "mode": "static",    "words": 6},
    "punch":          {"name": "Punch",         "desc": "1-2 huge words that pop in with impact",    "swatch": ["#0d0d0d", "#FFFFFF", "#FFE600"], "font": "Khand Bold",           "deva": "Khand Bold",   "cap": 74, "upper": True,  "bord": 0.12, "shad": 0.06, "shad_op": 0.55, "mode": "keyword",   "accent": "#FFE600", "words": 2},
    "bounce":         {"name": "Bounce In",     "desc": "Spoken word springs in bright orange",      "swatch": ["#121212", "#FFFFFF", "#FF8A1F"], "font": "Poppins Bold",         "deva": "Poppins Bold", "cap": 46, "upper": True,  "bord": 0.15, "shad": 0.06, "shad_op": 0.50, "mode": "bounce",    "accent": "#FF8A1F", "words": 4},
    "typewriter":     {"name": "Typewriter",    "desc": "Words reveal one by one as spoken",         "swatch": ["#262626", "#FFFFFF", "#9a9a9a"], "font": "Mukta Bold",           "deva": "Mukta Bold",   "cap": 42, "upper": False, "bord": 0.08, "shad": 0.04, "shad_op": 0.55, "mode": "reveal",    "words": 5},
    "neon":           {"name": "Neon Glow",     "desc": "Pink neon glow with cyan active word",      "swatch": ["#0b0710", "#FF3DCB", "#7DF9FF"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 46, "upper": True,  "bord": 0.08, "shad": 0.00, "blur": 0.04, "fill": "#FFF2FB", "outline_col": "#FF3DCB", "mode": "highlight", "accent": "#7DF9FF", "words": 4},
    "cinema":         {"name": "Cinema",        "desc": "Subtle film-style subtitles",               "swatch": ["#1d2326", "#F7F7F7", "#101010"], "font": "Mukta Bold",           "deva": "Mukta Bold",   "cap": 36, "upper": False, "bord": 0.06, "shad": 0.05, "shad_op": 0.65, "mode": "static",    "words": 7},
    "keyword":        {"name": "Keyword Gold",  "desc": "Important words automatically turn gold",   "swatch": ["#14181e", "#FFFFFF", "#FFD400"], "font": "Poppins Bold",         "deva": "Poppins Bold", "cap": 46, "upper": False, "bord": 0.15, "shad": 0.06, "shad_op": 0.50, "mode": "keyword",   "accent": "#FFD400", "words": 5},
    # Backward-compatible aliases for old SubtitleStudio IDs
    "simple":         {"name": "Simple Clean",  "desc": "Clean white text with soft outline",        "swatch": ["#1b1b1b", "#FFFFFF", "#000000"], "font": "Poppins Bold",         "deva": "Mukta Bold",   "cap": 42, "upper": False, "bord": 0.13, "shad": 0.06, "shad_op": 0.45, "mode": "static",    "words": 5},
    "word-highlight": {"name": "Word Pop",      "desc": "Active word pops bright yellow",            "swatch": ["#141414", "#FFFFFF", "#FFE600"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 48, "upper": True,  "bord": 0.16, "shad": 0.07, "shad_op": 0.50, "mode": "pop",       "accent": "#FFE600", "words": 4},
    "bold":           {"name": "Bold Yellow",   "desc": "High-impact yellow capitals",               "swatch": ["#111111", "#FFE600", "#000000"], "font": "Montserrat ExtraBold", "deva": "Khand Bold",   "cap": 50, "upper": True,  "bord": 0.16, "shad": 0.07, "shad_op": 0.55, "fill": "#FFE600", "mode": "static",    "words": 4},
    "rounded":        {"name": "Rounded Box",   "desc": "Dark box behind crisp bold text",           "swatch": ["#222222", "#FFFFFF", "#8995A5"], "font": "Poppins Bold",         "deva": "Mukta Bold",   "cap": 40, "upper": False, "bord": 0.24, "shad": 0.00, "box": True, "box_col": "#202020", "box_op": 0.78, "mode": "static",    "words": 5},
    "sentence-box":   {"name": "Sentence Box",  "desc": "Soft black backing box",                    "swatch": ["#101010", "#FFFFFF", "#00CFFF"], "font": "Poppins Bold",         "deva": "Mukta Bold",   "cap": 40, "upper": False, "bord": 0.26, "shad": 0.00, "box": True, "box_col": "#000000", "box_op": 0.68, "mode": "static",    "words": 6},
    "outline":        {"name": "Heavy Outline", "desc": "Thick crisp stroke around text",            "swatch": ["#101827", "#FFFFFF", "#000000"], "font": "Montserrat ExtraBold", "deva": "Poppins Bold", "cap": 46, "upper": True,  "bord": 0.20, "shad": 0.00, "mode": "static",    "words": 4},
    "minimal":        {"name": "Minimal",       "desc": "Light clean shadow, no clutter",            "swatch": ["#1e2426", "#FFFFFF", "#BD42FF"], "font": "Mukta Bold",           "deva": "Mukta Bold",   "cap": 38, "upper": False, "bord": 0.06, "shad": 0.05, "shad_op": 0.45, "mode": "static",    "words": 6},
    "glass":          {"name": "Glass Cyan",    "desc": "Icy cyan outline with glow",                "swatch": ["#071b24", "#E8FFFF", "#00D9FF"], "font": "Poppins Bold",         "deva": "Poppins Bold", "cap": 44, "upper": False, "bord": 0.09, "shad": 0.00, "blur": 0.05, "fill": "#E8FFFF", "outline_col": "#00D9FF", "mode": "highlight", "accent": "#7DF9FF", "words": 4},
}

PUBLIC_TEMPLATE_IDS = [
    "spotlight", "classic", "lime", "karaoke",
    "wordbox", "blackbox", "punch", "bounce",
    "typewriter", "neon", "keyword", "cinema",
]


def template_list() -> list[dict]:
    return [
        {
            "id": tid,
            "name": TEMPLATES[tid]["name"],
            "desc": TEMPLATES[tid]["desc"],
            "swatch": TEMPLATES[tid]["swatch"],
            "default_words": TEMPLATES[tid].get("words", 4),
            "accent": TEMPLATES[tid].get("accent", "#FFE600"),
            "fill": TEMPLATES[tid].get("fill", "#FFFFFF"),
        }
        for tid in PUBLIC_TEMPLATE_IDS
    ]


def _pick_font(requested: str, spec: dict, has_devanagari: bool) -> str:
    clean = re.sub(r"[^A-Za-z0-9 _-]", "", requested or "").strip()[:40]
    if clean and clean.lower() != "auto":
        return clean
    if has_devanagari:
        return spec.get("deva", "Mukta Bold")
    return spec.get("font", "Montserrat ExtraBold")


def _fmt_word(text: str, upper: bool) -> str:
    out = str(text or "").strip()
    if upper and not is_deva(out):
        out = out.upper()
    return _esc_ass(out)


def build_ass(
    rows: list[dict],
    *,
    width: int,
    height: int,
    template: str = "spotlight",
    caption_mode: str = "auto",
    font_size: int = 26,
    preview_height: float = 0.0,
    position_x: float = 50.0,
    position_y: float = 82.0,
    text_color: str = "#FFFFFF",
    accent_color: Optional[str] = None,
    font_name: str = "auto",
) -> str:
    """Build a valid libass v4+ ASS script with proper single-backslash tags."""
    width, height = max(2, int(width)), max(2, int(height))
    scale = height / preview_height if preview_height > 40 else height / 360.0
    size = max(20, min(round(int(font_size) * scale), 260))

    has_deva = any(is_deva(r.get("text", "")) for r in rows)
    if has_deva:
        size = round(size * 1.06)

    px = max(4.0, min(float(position_x), 96.0)) * width / 100.0
    py = max(5.0, min(float(position_y), 95.0)) * height / 100.0

    spec = TEMPLATES.get(template, TEMPLATES["spotlight"])
    font = _pick_font(font_name, spec, has_deva)

    user_white = (text_color or "").strip().lower() in ("", "#ffffff")
    fill_hex = spec.get("fill", "#FFFFFF") if (spec.get("fill") and user_white) else (text_color or "#FFFFFF")
    primary = _hex_to_ass(fill_hex, 1.0)
    accent_hex = accent_color or spec.get("accent", "#FFE600")
    accent = _hex_to_ass(accent_hex, 1.0)
    outline_col = _hex_to_ass(spec.get("outline_col", "#000000"), 1.0)
    shad_col = _hex_to_ass(spec.get("shad_col", "#000000"), spec.get("shad_op", 0.50))

    use_box = bool(spec.get("box", False))
    border_style = 3 if use_box else 1
    bord_px = max(1, round(size * float(spec.get("bord", 0.14))))
    shad_px = max(0, round(size * float(spec.get("shad", 0.0))))
    blur_px = round(size * float(spec.get("blur", 0.0)), 1)
    back_col = _hex_to_ass(spec.get("box_col", "#000000"), spec.get("box_op", 0.72)) if use_box else shad_col
    upper = bool(spec.get("upper", False))
    margin_x = max(24, round(width * 0.06))
    margin_v = max(24, round(height * 0.05))

    if caption_mode == "word":
        mode = "word"
    elif caption_mode == "karaoke":
        mode = "karaoke"
    elif caption_mode == "sentence":
        mode = spec.get("mode", "static")
    else:
        mode = spec.get("mode", "static")

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},{size},{primary},{accent},{outline_col if not use_box else back_col},{back_col},1,0,0,0,100,100,0,0,{border_style},{bord_px},{shad_px},5,{margin_x},{margin_x},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    blur_tag = f"\\blur{blur_px}" if blur_px > 0 else ""
    base_pos = f"{{\\an5\\pos({px:.0f},{py:.0f}){blur_tag}}}"
    events: list[str] = []

    for row in rows:
        start = max(0.0, float(row.get("start", 0.0)))
        end = max(start + 0.1, float(row.get("end", start + 1.0)))
        words = [w for w in (row.get("words") or []) if str(w.get("text", "")).strip()]

        if mode == "word" and words:
            for w in words:
                ws = max(start, float(w.get("start", start)))
                we = min(end, max(ws + 0.06, float(w.get("end", end))))
                wt = _fmt_word(w["text"], upper)
                tag = f"{{\\an5\\pos({px:.0f},{py:.0f})\\fscx88\\fscy88\\t(0,70,\\fscx106\\fscy106)\\t(70,150,\\fscx100\\fscy100){blur_tag}}}"
                events.append(f"Dialogue: 0,{_ts_ass(ws)},{_ts_ass(we)},Default,,0,0,0,,{tag}{wt}")
            continue

        if mode == "karaoke" and words:
            parts = []
            for w in words:
                ws = max(start, float(w.get("start", start)))
                we = min(end, max(ws + 0.06, float(w.get("end", end))))
                dur_cs = max(1, round((we - ws) * 100))
                parts.append(f"{{\\kf{dur_cs}}}{_fmt_word(w['text'], upper)}")
            events.append(f"Dialogue: 0,{_ts_ass(start)},{_ts_ass(end)},Default,,0,0,0,,{base_pos}{' '.join(parts)}")
            continue

        if mode in {"pop", "highlight", "bounce"} and words:
            for active_idx, w in enumerate(words):
                ws = max(start, float(w.get("start", start)))
                we = (
                    max(ws + 0.06, float(words[active_idx + 1].get("start", w.get("end", end))))
                    if active_idx + 1 < len(words)
                    else max(ws + 0.06, end)
                )
                we = min(end, we)
                tokens = []
                for j, x in enumerate(words):
                    tok = _fmt_word(x["text"], upper)
                    if j == active_idx:
                        if mode == "bounce":
                            tokens.append(f"{{\\c{accent}\\fscx114\\fscy114\\t(0,110,\\fscx104\\fscy104)}}{tok}{{\\r}}")
                        elif mode == "pop":
                            tokens.append(f"{{\\c{accent}\\fscx107\\fscy107}}{tok}{{\\r}}")
                        else:
                            tokens.append(f"{{\\c{accent}}}{tok}{{\\r}}")
                    else:
                        tokens.append(tok)
                events.append(f"Dialogue: 0,{_ts_ass(ws)},{_ts_ass(we)},Default,,0,0,0,,{base_pos}{' '.join(tokens)}")
            continue

        if mode == "reveal" and words:
            for active_idx, w in enumerate(words):
                ws = max(start, float(w.get("start", start)))
                we = (
                    max(ws + 0.06, float(words[active_idx + 1].get("start", w.get("end", end))))
                    if active_idx + 1 < len(words)
                    else max(ws + 0.06, end)
                )
                we = min(end, we)
                shown = " ".join(_fmt_word(x["text"], upper) for x in words[:active_idx + 1])
                events.append(f"Dialogue: 0,{_ts_ass(ws)},{_ts_ass(we)},Default,,0,0,0,,{base_pos}{shown}")
            continue

        if mode == "keyword" and words:
            tokens = []
            for x in words:
                tok = _fmt_word(x["text"], upper)
                if _is_keyword(x["text"]):
                    tokens.append(f"{{\\c{accent}}}{tok}{{\\r}}")
                else:
                    tokens.append(tok)
            events.append(f"Dialogue: 0,{_ts_ass(start)},{_ts_ass(end)},Default,,0,0,0,,{base_pos}{' '.join(tokens)}")
            continue

        txt = _fmt_word(row.get("text", ""), upper)
        if txt:
            fade = "\\fad(60,60)" if template in {"simple", "minimal", "cinema"} else ""
            events.append(f"Dialogue: 0,{_ts_ass(start)},{_ts_ass(end)},Default,,0,0,0,,{{\\an5\\pos({px:.0f},{py:.0f}){fade}{blur_tag}}}{txt}")

    return "\n".join(header + events) + "\n"


def ass_filter_arg(ass_filename: str) -> str:
    """Build FFmpeg `ass=` filter string including bundled fontsdir when present."""
    if FONTS_DIR.is_dir() and any(FONTS_DIR.glob("*.ttf")):
        fdir = str(FONTS_DIR).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        return f"ass={ass_filename}:fontsdir='{fdir}'"
    return f"ass={ass_filename}"


def render_srt(rows: Iterable[dict]) -> str:
    out = []
    for idx, r in enumerate(rows, 1):
        a = _ts_plain(float(r.get("start", 0.0)), ",")
        b = _ts_plain(max(float(r.get("end", 0.5)), float(r.get("start", 0.0)) + 0.1), ",")
        out.append(f"{idx}\n{a} --> {b}\n{str(r.get('text', '')).strip()}\n\n")
    return "".join(out)


def render_vtt(rows: Iterable[dict]) -> str:
    out = ["WEBVTT\n\n"]
    for r in rows:
        a = _ts_plain(float(r.get("start", 0.0)), ".")
        b = _ts_plain(max(float(r.get("end", 0.5)), float(r.get("start", 0.0)) + 0.1), ".")
        out.append(f"{a} --> {b}\n{str(r.get('text', '')).strip()}\n\n")
    return "".join(out)


def render_txt(rows: Iterable[dict], include_timestamps: bool = False) -> str:
    lines = []
    for r in rows:
        txt = str(r.get("text", "")).strip()
        if not txt:
            continue
        if include_timestamps:
            lines.append(f"[{_ts_plain(float(r.get('start', 0.0)), '.')[:8]}] {txt}")
        else:
            lines.append(txt)
    return "\n".join(lines) + ("\n" if lines else "")
