"""
Cutter Shorts web UI. Pipeline runs inside the app.
Run: python -m uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from core.config import Settings
from core import STT as stt_mod
from core import LLM as llm_mod
from core.render import render_clip, MUSIC_EXT
from core.cover import generate_cover, palette_for, gradient_angle_for


ROOT = Path(__file__).parent
UPLOADS = ROOT / "uploads"
OUTPUT = ROOT / "output"
WORKROOT = OUTPUT / "_work"
ENV_FILE = ROOT / ".env"

UPLOADS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)
WORKROOT.mkdir(exist_ok=True)

app = FastAPI(title="Cutter Shorts")
app.mount("/output", StaticFiles(directory=str(OUTPUT)), name="output")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


# ============================================================
#  .env helpers
# ============================================================

def read_env() -> dict[str, str]:
    if not ENV_FILE.exists():
        return {}
    out = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def write_env(updates: dict[str, str]) -> None:
    lines: list[str] = []
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    keys_seen = set()
    new_lines = []
    for line in lines:
        m = re.match(r"^([A-Z0-9_]+)\s*=", line)
        if m and m.group(1) in updates:
            k = m.group(1)
            new_lines.append(f"{k}={updates[k]}")
            keys_seen.add(k)
        else:
            new_lines.append(line)
    for k, v in updates.items():
        if k not in keys_seen:
            new_lines.append(f"{k}={v}")
    ENV_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _env_bool(key: str, default: bool = False) -> bool:
    env = read_env()
    v = env.get(key)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _env_opt_float(env: dict[str, str], key: str) -> float | None:
    v = (env.get(key) or "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


# ============================================================
#  Debug Cache Helpers
# ============================================================

def get_cache_path(slug: str, name: str) -> Path:
    return OUTPUT / slug / f"_cache_{name}.json"


def save_cache(slug: str, name: str, data: dict | list) -> None:
    if not _env_bool("DEBUG_MODE", False):
        return
    p = get_cache_path(slug, name)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    STATE.log_line(f"[CACHE] Saved {name}.json")


def load_cache(slug: str, name: str) -> dict | list | None:
    if not _env_bool("DEBUG_MODE", False):
        return None
    p = get_cache_path(slug, name)
    if p.exists():
        try:
            STATE.log_line(f"[CACHE] Loaded {name}.json (skip stage)")
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _transcript_cache_ok(cached, signature: str | None = None) -> bool:
    """Кэш транскрипта годится только для актуального Parakeet-конфига."""
    if not isinstance(cached, dict) or not cached.get("segments"):
        return False
    if (cached.get("stt_engine") or "").strip().lower() != "parakeet":
        return False
    cached_sig = cached.get("stt_signature")
    if signature and cached_sig != signature:
        return False
    if cached.get("transcript_version") != getattr(stt_mod, "TRANSCRIPT_VERSION", 1):
        return False
    return True


def _clips_cache_ok(cached) -> bool:
    """Кэш клипов актуален только если в нём есть относительный таймкод хука.

    Старые кэши (DEBUG_MODE) хранили только абсолютный hook_time и из-за этого
    хук ломался на всех клипах, кроме первого. Кэши без hook_seg/hook_source
    тоже устарели: в них хук искался без детерминированного фолбэка.
    Плюс требуем актуальную версию смысловой нарезки (split_version), иначе
    останутся дыры между главами и короткие обрывки.
    Такой кэш перегенерируем.
    """
    if not isinstance(cached, list) or not cached:
        return False
    for c in cached:
        if not isinstance(c, dict) or "hook_time_rel" not in c:
            return False
        # Кэши до смысловой нарезки содержали дыры между главами и короткие
        # обрывки — пересобираем их по новой логике.
        if c.get("split_version") != llm_mod.split_signature():
            return False
        dbg = c.get("_debug")
        if not isinstance(dbg, dict) or "hook_source" not in dbg:
            return False
        # Старые кэши могли содержать клип на 15+ минут (последний тянулся до
        # конца видео). Такие клипы пересобираются на серии ≤ CLIP_MAX_SEC.
        if float(c.get("duration") or 0) > llm_mod.MAX_CLIP_SEC + 0.5:
            return False
    return True


# ============================================================
#  Slug / project dirs
# ============================================================

def slugify(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^\w\s\-]", "", name, flags=re.UNICODE)
    name = re.sub(r"\s+", "_", name)
    name = name[:60].strip("_")
    return name or "project"


def make_project_dir(video_name: str, project_name: str | None) -> tuple[str, Path]:
    """Всегда создаёт НОВУЮ папку."""
    if project_name and project_name.strip():
        base = slugify(project_name)
    else:
        base = slugify(Path(video_name).stem)

    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = f"{base}_{ts}"
    path = OUTPUT / slug
    counter = 1
    while path.exists():
        slug = f"{base}_{ts}_{counter}"
        path = OUTPUT / slug
        counter += 1
    path.mkdir(parents=True, exist_ok=True)
    return slug, path


# ============================================================
#  project.json helpers
# ============================================================

def project_json_path(slug: str) -> Path:
    return OUTPUT / slug / "project.json"


def read_project(slug: str) -> dict | None:
    p = project_json_path(slug)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_project(slug: str, data: dict) -> None:
    p = project_json_path(slug)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def update_project(slug: str, **kwargs) -> None:
    d = read_project(slug) or {}
    d.update(kwargs)
    write_project(slug, d)


# ============================================================
#  Pipeline state
# ============================================================

class PipelineState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.running: bool = False
        self.cancelled: bool = False
        self.stage: str = "idle"
        self.log: list[str] = []
        self.transcript: Optional[dict] = None
        self.clips: Optional[list] = None
        self.progress: float = 0.0
        self.current_clip: int = 0
        self.total_clips: int = 0
        self.error: Optional[str] = None
        self.project_slug: str = ""
        self.project_dir: Optional[Path] = None
        self.video_name: str = ""

    def log_line(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log.append(f"[{ts}] {msg}")
        if len(self.log) > 2000:
            self.log = self.log[-1000:]

    def to_dict(self) -> dict:
        return {
            "running": self.running,
            "stage": self.stage,
            "progress": self.progress,
            "current_clip": self.current_clip,
            "total_clips": self.total_clips,
            "error": self.error,
            "project": self.project_slug,
            "video": self.video_name,
            "log": self.log[-200:],
        }


STATE = PipelineState()


# ============================================================
#  Settings
# ============================================================

def build_settings() -> Settings:
    env = read_env()

    def _f(k, d):
        try: return float(env.get(k, d))
        except ValueError: return d

    def _i(k, d):
        try: return int(env.get(k, d))
        except ValueError: return d

    return Settings(
        width=1080, height=1920, fps=30,
        video_encoder=env.get("VIDEO_ENCODER", "h264_amf"),
        preset=env.get("PRESET", "veryfast"),
        crf=_i("CRF", 22),
        loudness_lufs=_f("LOUDNESS_LUFS", -14.0),
        voice_speed=_f("VOICE_SPEED", 1.0),
        subs_font=env.get("SUBS_FONT", "Arial"),
        subs_font_size=_i("SUBS_FONT_SIZE", 64),
        subs_margin_v=_i("SUBS_MARGIN_V", 200),
        subs_max_words_per_line=_i("SUBS_MAX_WORDS_PER_LINE", 4),
        subs_highlight_color=env.get("SUBS_HIGHLIGHT_COLOR", "&H0000FFFF"),
        subs_base_color=env.get("SUBS_BASE_COLOR", "&H00FFFFFF"),
        subs_animation=env.get("SUBS_ANIMATION", "pop").strip().lower(),
        hook_subs_font=env.get("HOOK_SUBS_FONT", "").strip(),
        hook_subs_font_size=_i("HOOK_SUBS_FONT_SIZE", 0),
        hook_subs_color=env.get("HOOK_SUBS_COLOR", "&H0000FFFF").strip(),
        hook_subs_highlight_color=env.get("HOOK_SUBS_HIGHLIGHT_COLOR", "&H000000FF").strip(),
        hook_subs_outline=_i("HOOK_SUBS_OUTLINE", 6),
        hook_subs_shadow=_i("HOOK_SUBS_SHADOW", 3),
        hook_subs_alignment=_i("HOOK_SUBS_ALIGNMENT", 5),
        music_volume=_f("MUSIC_VOLUME", 0.0),
        music_ducking=env.get("MUSIC_DUCKING", "true").strip().lower()
        in {"1", "true", "yes", "on"},
        music_dir=env.get("MUSIC_DIR", "music").strip(),
        music_file=env.get("MUSIC_FILE", "").strip(),
        cover_enabled=env.get("COVER_ENABLED", "true").strip().lower()
        in {"1", "true", "yes", "on"},
        cover_title=env.get("COVER_TITLE", "").strip(),
        cover_title_llm=env.get("COVER_TITLE_LLM", "true").strip().lower()
        in {"1", "true", "yes", "on"},
        cover_title_max_words=max(2, min(8, _i("COVER_TITLE_MAX_WORDS", 4))),
        cover_topic=env.get("COVER_TOPIC", "").strip(),
        cover_part_template=env.get("COVER_PART_TEMPLATE", "Часть {n}").strip()
        or "Часть {n}",
        cover_font=env.get("COVER_FONT", "").strip(),
        cover_seed=env.get("COVER_SEED", "").strip(),
    )


# ============================================================
#  Pipeline steps
# ============================================================

def _check_cancel():
    if STATE.cancelled:
        raise RuntimeError("cancelled by user")


async def step_stt(video_path: Path):
    env = read_env()
    STATE.stage = "stt"

    model_dir = env.get("PARAKEET_MODEL_DIR", "models/parakeet-tdt-0.6b-v3").strip()
    if model_dir and not Path(model_dir).is_absolute():
        model_dir = str(ROOT / model_dir)

    stt_mod.PARAKEET_MODEL = env.get(
        "PARAKEET_MODEL", "nemo-parakeet-tdt-0.6b-v3"
    ).strip()
    stt_mod.PARAKEET_MODEL_DIR = model_dir
    stt_mod.PARAKEET_QUANTIZATION = env.get("PARAKEET_QUANTIZATION", "int8").strip()
    stt_mod.PARAKEET_VAD = env.get("PARAKEET_VAD", "silero").strip()
    stt_mod.PARAKEET_USE_VAD = _env_bool("PARAKEET_USE_VAD", True)
    stt_mod.PARAKEET_LANGUAGE = env.get("PARAKEET_LANGUAGE", "").strip()
    stt_mod.PARAKEET_VAD_THRESHOLD = _env_opt_float(env, "PARAKEET_VAD_THRESHOLD")
    stt_mod.PARAKEET_VAD_MIN_SILENCE_MS = _env_opt_float(
        env, "PARAKEET_VAD_MIN_SILENCE_MS"
    )
    stt_mod.PARAKEET_VAD_MAX_SPEECH_S = _env_opt_float(
        env, "PARAKEET_VAD_MAX_SPEECH_S"
    )

    stt_signature = "|".join([
        "parakeet",
        stt_mod.PARAKEET_MODEL,
        stt_mod.PARAKEET_QUANTIZATION,
        "1" if stt_mod.PARAKEET_USE_VAD else "0",
        stt_mod.PARAKEET_VAD,
    ])

    # 1. Проверяем кэш
    cached = load_cache(STATE.project_slug, "transcript")
    if cached and not _transcript_cache_ok(cached, stt_signature):
        STATE.log_line("STT: transcript cache is outdated or not Parakeet — regenerating")
        cached = None
    if cached:
        STATE.transcript = cached
        STATE.log_line(f"STT: done (from cache), segments {len(cached['segments'])}")
        return

    # 2. Запускаем STT
    STATE.log_line(f"STT: video {video_path.name}")
    STATE.log_line(
        f"STT: Parakeet {stt_mod.PARAKEET_MODEL} "
        f"(quantization={stt_mod.PARAKEET_QUANTIZATION or 'none'})"
    )
    STATE.progress = 0.0

    loop = asyncio.get_event_loop()

    def _run():
        tr = stt_mod.transcribe(str(video_path))
        tr = stt_mod.align_words(tr)
        return tr

    transcript = await loop.run_in_executor(None, _run)
    _check_cancel()

    transcript["stt_engine"] = "parakeet"
    transcript["stt_model"] = stt_mod.PARAKEET_MODEL
    transcript["stt_signature"] = stt_signature

    STATE.transcript = transcript
    STATE.log_line(f"STT: done, segments {len(transcript['segments'])}")
    STATE.progress = 0.0

    # 3. Сохраняем в кэш
    save_cache(STATE.project_slug, "transcript", transcript)


def _apply_llm_env(env: dict[str, str]) -> None:
    llm_mod.LLM_BASE_URL = env.get("LLM_BASE_URL", "http://26.217.1.47:1234/v1")
    llm_mod.LLM_API_KEY = env.get("LLM_API_KEY", "lm-studio")
    llm_mod.LLM_MODEL = env.get("LLM_MODEL", "local-model")
    llm_mod.REQUEST_TIMEOUT = int(env.get("LLM_TIMEOUT", "600"))

    # Длина серии: секунды исходного видео (до VOICE_SPEED). Пустое/битое
    # значение оставляет дефолт из core/LLM.py.
    def _clip_sec(key: str, current: float) -> float:
        value = _env_opt_float(env, key)
        return float(value) if value is not None and value > 0 else current

    llm_mod.MIN_CLIP_SEC = _clip_sec("CLIP_MIN_SEC", llm_mod.MIN_CLIP_SEC)
    llm_mod.TARGET_CLIP_MIN_SEC = _clip_sec(
        "CLIP_TARGET_MIN_SEC", llm_mod.TARGET_CLIP_MIN_SEC,
    )
    llm_mod.TARGET_CLIP_MAX_SEC = _clip_sec(
        "CLIP_TARGET_MAX_SEC", llm_mod.TARGET_CLIP_MAX_SEC,
    )
    llm_mod.MAX_CLIP_SEC = _clip_sec("CLIP_MAX_SEC", llm_mod.MAX_CLIP_SEC)

    llm_mod._client = None


async def _ensure_cover_title(clips: list) -> None:
    """Один раз придумывает короткое название серии и сохраняет в project.json."""
    env = read_env()
    if not _env_bool("COVER_ENABLED", True):
        return
    if (env.get("COVER_TITLE") or "").strip():
        return  # ручное название важнее
    meta = read_project(STATE.project_slug) or {}
    if str(meta.get("cover_title") or "").strip():
        return  # уже сгенерировано — не меняем при повторных рендерах
    if not _env_bool("COVER_TITLE_LLM", True):
        return
    try:
        max_words = max(2, min(8, int((env.get("COVER_TITLE_MAX_WORDS") or "4").strip())))
    except ValueError:
        max_words = 4

    STATE.log_line(f"Cover: generating series title with LLM (max {max_words} words)...")
    loop = asyncio.get_event_loop()
    try:
        title = await loop.run_in_executor(
            None, llm_mod.generate_series_title,
            STATE.transcript, clips, max_words,
        )
    except Exception as e:
        STATE.log_line(f"Cover: title LLM ERROR: {type(e).__name__}: {e}")
        return
    title = (title or "").strip()
    if not title:
        STATE.log_line("Cover: LLM returned empty title, falling back to project title")
        return
    update_project(
        STATE.project_slug, cover_title=title, cover_title_source="llm",
    )
    STATE.log_line(f'Cover: series title "{title}"')


async def step_llm():
    env = read_env()
    STATE.stage = "llm"
    _apply_llm_env(env)

    # 1. Проверяем кэш
    cached = load_cache(STATE.project_slug, "clips")
    if cached and not _clips_cache_ok(cached):
        STATE.log_line("LLM: clips cache is outdated (no relative hook), regenerating")
        cached = None
    if cached:
        STATE.clips = cached
        STATE.log_line(f"LLM: done (from cache), chapters {len(cached)}")
        update_project(
            STATE.project_slug,
            clips=[
                {
                    "index": i + 1,
                    "start": c["start"],
                    "end": c["end"],
                    "duration": c["duration"],
                    "skip": bool(c.get("skip", False)),
                    "part": c.get("part", ""),
                    "description": c.get("description", ""),
                    "tags": c.get("tags", ""),
                    "file": None,
                    "status": "pending",
                }
                for i, c in enumerate(cached)
            ],
        )
        await _ensure_cover_title(cached)
        return

    # 2. Запускаем LLM
    STATE.log_line("LLM: splitting into chapters...")

    loop = asyncio.get_event_loop()
    
    try:
        clips = await loop.run_in_executor(None, llm_mod.split_into_clips, STATE.transcript)
    except Exception as e:
        STATE.log_line(f"LLM ERROR: {type(e).__name__}: {e}")
        raise e
        
    _check_cancel()

    STATE.clips = clips
    STATE.log_line(f"LLM: done, chapters {len(clips)}")
    
    # Лог дебага
    for i, c in enumerate(clips, 1):
        dbg = c.get("_debug", {})
        STATE.log_line(f"  {i}. segs {c['start_seg']}-{c['end_seg']} ({c['duration']:.1f}s)")
        
        if dbg:
            q_s = dbg.get("q_start", "")[:40]
            s_s = dbg.get("sim_start", 0)
            q_e = dbg.get("q_end", "")[:40]
            s_e = dbg.get("sim_end", 0)

            s_mark = "(!)" if s_s < 60 else ""
            e_mark = "(!)" if s_e < 60 else ""

            STATE.log_line(f"     match start: {s_s:.0f}% {s_mark} \"{q_s}...\"")
            STATE.log_line(f"     match end:   {s_e:.0f}% {e_mark} \"{q_e}...\"")

            if c.get("hook_dur"):
                q_h = dbg.get("hook_text") or dbg.get("q_hook", "")
                s_h = dbg.get("sim_hook", 0)
                src = dbg.get("hook_source")
                src_mark = ""
                if src == "segment":
                    src_mark = " [segment fallback]"
                elif src == "clip_end":
                    src_mark = " [clip-end fallback]"
                STATE.log_line(
                    f"     hook: {c['hook_dur']:.2f}s at +{c.get('hook_time_rel') or 0:.2f}s "
                    f"({s_h:.0f}%) \"{q_h[:50]}\"{src_mark}"
                )
            else:
                STATE.log_line("     hook: NOT FOUND (no cold open)")

        if c.get("part"):
            STATE.log_line(f"     part: {c['part']}")
            
    # 3. Сохраняем в кэш
    save_cache(STATE.project_slug, "clips", clips)

    # 4. Пишем в проект
    update_project(
        STATE.project_slug,
        clips=[
            {
                "index": i + 1,
                "start": c["start"],
                "end": c["end"],
                "duration": c["duration"],
                "skip": bool(c.get("skip", False)),
                "part": c.get("part", ""),
                "description": c.get("description", ""),
                "tags": c.get("tags", ""),
                "file": None,
                "status": "pending",
            }
            for i, c in enumerate(clips)
        ],
    )
    await _ensure_cover_title(clips)


def _pick_music(settings: Settings, rng: random.Random) -> Path | None:
    """Один трек на всё видео: MUSIC_FILE или случайный из MUSIC_DIR."""
    if settings.music_volume <= 0:
        return None

    if settings.music_file:
        p = Path(settings.music_file)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            return p
        STATE.log_line(f"Music: file not found: {p}")
        return None

    music_dir = Path(settings.music_dir or "music")
    if not music_dir.is_absolute():
        music_dir = ROOT / music_dir
    if not music_dir.is_dir():
        STATE.log_line(f"Music: dir not found: {music_dir} (MUSIC_VOLUME=0 to disable)")
        return None

    tracks = sorted(
        p for p in music_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in MUSIC_EXT
    )
    if not tracks:
        STATE.log_line(f"Music: no tracks in {music_dir}")
        return None
    return rng.choice(tracks)


async def step_render(video_path: Path):
    env = read_env()
    STATE.stage = "render"
    settings = build_settings()
    skip_ads = env.get("SKIP_ADS", "true").lower() in {"1", "true", "yes", "on"}
    hook_sec = float(env.get("HOOK_SEC", "2.5"))
    hook_pause = _env_opt_float(env, "HOOK_PAUSE")
    if hook_pause is None:
        hook_pause = 0.35
    hook_pause = max(0.0, hook_pause)
    with_subtitles = env.get("WITH_SUBTITLES", "true").lower() in {"1", "true", "yes", "on"}

    attention_dir = ROOT / env.get("ATTENTION_DIR", "backgrounds/attention")
    media_dir = ROOT / env.get("MEDIA_DIR", "backgrounds/media")
    bg_ext = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

    if not attention_dir.is_dir():
        raise RuntimeError(f"Attention dir not found: {attention_dir}")
    if not media_dir.is_dir():
        raise RuntimeError(f"Media dir not found: {media_dir}")

    att_files = sorted(p for p in attention_dir.rglob("*") if p.suffix.lower() in bg_ext)
    med_files = sorted(p for p in media_dir.rglob("*") if p.suffix.lower() in bg_ext)
    if not att_files:
        raise RuntimeError(f"No videos in {attention_dir}")
    if not med_files:
        raise RuntimeError(f"No videos in {media_dir}")

    def _dur(p: Path) -> float:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(p)],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        try:
            return float(out)
        except ValueError:
            return 0.0

    med_durs = {p: _dur(p) for p in med_files}
    rng = random.Random()

    music_track = _pick_music(settings, rng)
    if music_track is not None:
        STATE.log_line(
            f"Music: {music_track.name} (volume={settings.music_volume:.2f}, "
            f"ducking={settings.music_ducking})"
        )

    assert STATE.project_dir is not None
    for old in STATE.project_dir.glob("clip_*.mp4"):
        old.unlink()

    # Обложка: один градиент на всю серию, текст и номер части — на каждый клип.
    project_meta = read_project(STATE.project_slug) or {}
    cover_title = (
        (settings.cover_title or "").strip()
        or str(project_meta.get("cover_title") or "").strip()
        or str(project_meta.get("title") or "").strip()
        or Path(video_path.name).stem
    )
    cover_seed = (settings.cover_seed or "").strip() or STATE.project_slug
    cover_colors = palette_for(cover_seed) if settings.cover_enabled else None
    cover_angle = gradient_angle_for(cover_seed) if settings.cover_enabled else 32.0
    if settings.cover_enabled:
        for old in STATE.project_dir.glob("cover_*.png"):
            old.unlink()
        STATE.log_line(
            f"Cover: first frame, title=\"{cover_title}\", "
            f"topic=\"{settings.cover_topic}\", "
            f"gradient={cover_colors[0]}->{cover_colors[1]} angle={cover_angle:.0f}"
        )
    part_no = 0
    render_total = sum(
        1 for c in STATE.clips if not (skip_ads and c.get("skip"))
    )

    total = len(STATE.clips)
    STATE.total_clips = total
    STATE.current_clip = 0
    STATE.progress = 0.0
    STATE.log_line(
        f"Render: {total} chapters, skip_ads={skip_ads}, "
        f"hook_pause={hook_pause:.2f}s, project={STATE.project_slug}"
    )

    loop = asyncio.get_event_loop()

    for idx, clip in enumerate(STATE.clips, 1):
        _check_cancel()

        if skip_ads and clip.get("skip"):
            STATE.log_line(f"[{idx}/{total}] SKIP (ad) {clip['start']:.1f}-{clip['end']:.1f}")
            _set_clip_status(STATE.project_slug, idx, "skipped")
            STATE.current_clip = idx
            STATE.progress = idx / total
            continue

        part_no += 1
        part_text = f"Часть {part_no}"
        if settings.cover_enabled:
            try:
                part_text = settings.cover_part_template.format(
                    n=part_no, total=render_total,
                )
            except (KeyError, ValueError, IndexError):
                part_text = f"Часть {part_no}"
            if not part_text.strip():
                part_text = f"Часть {part_no}"

        STATE.current_clip = idx
        hook_dbg = ""
        if clip.get("hook_dur"):
            hook_dbg = f" hook=+{clip.get('hook_time_rel') or 0:.1f}s/{clip['hook_dur']:.1f}s"
        STATE.log_line(
            f"[{idx}/{total}] {clip['start']:.1f}-{clip['end']:.1f} "
            f"({clip['duration']:.1f}s){hook_dbg}"
        )

        attention = rng.choice(att_files)

        # Видеоряд должен быть не короче финального аудио: основная история
        # ускоряется на voice_speed, а хук и пауза добавляются в начало.
        speed = settings.voice_speed if settings.voice_speed > 0 else 1.0
        audio_out_dur = clip["duration"] / speed
        if clip.get("hook_dur"):
            audio_out_dur += float(clip["hook_dur"]) / speed + hook_pause
        need_media = max(1.0, audio_out_dur - hook_sec)
        media_list = []
        total_d = 0.0
        pool = med_files[:]
        rng.shuffle(pool)
        i = 0
        while total_d < need_media + 2.0:
            p = pool[i % len(pool)]
            i += 1
            d = med_durs.get(p, 0.0)
            if d <= 0.1:
                continue
            media_list.append(p)
            total_d += d

        out = STATE.project_dir / f"clip_{idx:03d}.mp4"
        work = WORKROOT / f"clip_{idx:03d}"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        cover_path = STATE.project_dir / f"cover_{part_no:03d}.png"

        def _do_render(clip=clip, out=out, work=work,
                       attention=attention, media_list=media_list,
                       settings=settings, with_subtitles=with_subtitles,
                       hook_sec=hook_sec, hook_pause=hook_pause,
                       music_track=music_track, cover_path=cover_path,
                       part_text=part_text):
            cover = None
            if settings.cover_enabled and cover_colors is not None:
                try:
                    cover = generate_cover(
                        cover_path, settings.width, settings.height,
                        cover_title, part_text, cover_colors,
                        font_name=settings.cover_font or settings.subs_font,
                        angle=cover_angle,
                        topic=settings.cover_topic,
                    )
                except Exception as e:
                    STATE.log_line(f"  Cover ERROR: {type(e).__name__}: {e}")
            render_clip(
                video_path, clip, STATE.transcript, out, work, settings,
                attention=attention, media=media_list,
                with_subtitles=with_subtitles, hook_sec=hook_sec,
                hook_pause=hook_pause, music=music_track, cover=cover,
            )

        try:
            await loop.run_in_executor(None, _do_render)
        except Exception as e:
            STATE.log_line(f"  ERROR: {type(e).__name__}: {e}")
            _set_clip_status(STATE.project_slug, idx, "error")
            STATE.progress = idx / total
            continue

        _set_clip_rendered(STATE.project_slug, idx, out.name, out.stat().st_size)
        STATE.log_line(f"  OK: {out.name} ({out.stat().st_size / 1024 / 1024:.1f} MB)")
        if cover_path.exists():
            STATE.log_line(f"  cover: {part_text} ({cover_path.name})")
        STATE.progress = idx / total

    STATE.log_line("Render: done")


def _set_clip_status(slug: str, index: int, status: str):
    proj = read_project(slug)
    if not proj:
        return
    for cl in proj.get("clips", []):
        if cl.get("index") == index:
            cl["status"] = status
            break
    write_project(slug, proj)


def _set_clip_rendered(slug: str, index: int, filename: str, size: int):
    proj = read_project(slug)
    if not proj:
        return
    for cl in proj.get("clips", []):
        if cl.get("index") == index:
            cl["file"] = filename
            cl["status"] = "rendered"
            cl["size"] = size
            break
    write_project(slug, proj)


async def run_pipeline(video_path: Path, project_name: str | None = None):
    STATE.reset()
    STATE.running = True
    STATE.video_name = video_path.name

    debug_mode = _env_bool("DEBUG_MODE", False)
    reuse_slug = None
    
    # --- УМНЫЙ ПОИСК ПАПКИ ---
    if debug_mode:
        # Ищем самую свежую папку проекта для этого видео (по имени файла)
        # Проходим по всем папкам, сортируем по дате изменения (сначала новые)
        all_dirs = sorted(
            [d for d in OUTPUT.iterdir() if d.is_dir() and not d.name.startswith("_")],
            key=lambda d: d.stat().st_mtime,
            reverse=True
        )
        
        for pdir in all_dirs:
            pj = pdir / "project.json"
            if pj.exists():
                try:
                    data = json.loads(pj.read_text(encoding="utf-8"))
                    # Сравниваем имена файлов (на случай если путь отличается)
                    if data.get("video") == video_path.name:
                        reuse_slug = pdir.name
                        break
                except Exception:
                    pass

    # --- СОЗДАНИЕ / ПЕРЕИСПОЛЬЗОВАНИЕ ---
    if reuse_slug:
        slug = reuse_slug
        pdir = OUTPUT / slug
        STATE.log_line(f"Project: {slug} (REUSING FOR DEBUG)")
    else:
        slug, pdir = make_project_dir(video_path.name, project_name)
        STATE.log_line(f"Project: {slug}")
        STATE.log_line(f"Video: {video_path.name}")

    STATE.project_slug = slug
    STATE.project_dir = pdir

    # Очищаем старые клипы, чтобы не мешали новые
    for old in pdir.glob("clip_*.mp4"):
        old.unlink()

    # Если это новый проект (или файла нет), создаем project.json
    if not (pdir / "project.json").exists():
        auto_title = project_name.strip() if project_name and project_name.strip() \
                     else Path(video_path.name).stem
        write_project(slug, {
            "title": auto_title,
            "video": video_path.name,
            "created": time.time(),
            "tags": "",
            "description": "",
            "clips": [],
            "status": "running",
        })
    else:
        # Обновляем статус, не затирая title/tags/description
        update_project(slug, status="running")

    try:
        await step_stt(video_path)
        await step_llm()
        await step_render(video_path)
        STATE.stage = "done"
        STATE.log_line("=== DONE ===")
        update_project(slug, status="done")
    except RuntimeError as e:
        if "cancelled" in str(e):
            STATE.stage = "cancelled"
            STATE.log_line("=== CANCELLED ===")
            update_project(slug, status="cancelled")
        else:
            STATE.stage = "error"
            STATE.error = str(e)
            STATE.log_line(f"=== ERROR: {e} ===")
            update_project(slug, status="error")
    except Exception as e:
        STATE.stage = "error"
        STATE.error = f"{type(e).__name__}: {e}"
        STATE.log_line(f"=== ERROR: {STATE.error} ===")
        update_project(slug, status="error")
    finally:
        STATE.running = False
# ============================================================
#  Routes
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "no file")
    safe = re.sub(r"[^\w\.\-]", "_", file.filename)
    dest = UPLOADS / safe
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"ok": True, "filename": safe, "size": dest.stat().st_size}


@app.get("/api/settings")
async def get_settings():
    env = read_env()
    try:
        import onnx_asr  # noqa: F401
        parakeet_installed = True
    except ImportError:
        parakeet_installed = False
    return {
        "env": env,
        "video_files": [p.name for p in UPLOADS.glob("*") if p.is_file()],
        "parakeet_models": [
            {
                "value": "nemo-parakeet-tdt-0.6b-v3",
                "label": "Parakeet TDT 0.6B v3 (multilingual)",
            },
        ],
        "parakeet_installed": parakeet_installed,
    }


@app.post("/api/settings")
async def save_settings(payload: dict):
    allowed = {
        "VIDEO_PATH", "VOICE_SPEED", "HOOK_SEC", "HOOK_PAUSE",
        "SUBS_FONT", "SUBS_FONT_SIZE", "SUBS_MARGIN_V",
        "SUBS_MAX_WORDS_PER_LINE", "SUBS_ANIMATION", "WITH_SUBTITLES", "SKIP_ADS",
        "HOOK_SUBS_FONT", "HOOK_SUBS_FONT_SIZE", "HOOK_SUBS_COLOR",
        "HOOK_SUBS_HIGHLIGHT_COLOR", "HOOK_SUBS_OUTLINE",
        "HOOK_SUBS_SHADOW", "HOOK_SUBS_ALIGNMENT",
        "MUSIC_VOLUME", "MUSIC_DUCKING", "MUSIC_DIR", "MUSIC_FILE",
        "COVER_ENABLED", "COVER_TITLE", "COVER_TITLE_LLM",
        "COVER_TITLE_MAX_WORDS", "COVER_TOPIC", "COVER_PART_TEMPLATE",
        "COVER_FONT", "COVER_SEED",
        "VIDEO_ENCODER", "CRF", "PRESET", "LOUDNESS_LUFS",
        "PARAKEET_MODEL", "PARAKEET_MODEL_DIR",
        "PARAKEET_QUANTIZATION", "PARAKEET_VAD", "PARAKEET_USE_VAD",
        "PARAKEET_LANGUAGE", "PARAKEET_VAD_THRESHOLD",
        "PARAKEET_VAD_MIN_SILENCE_MS", "PARAKEET_VAD_MAX_SPEECH_S",
        "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_TIMEOUT",
        "ATTENTION_DIR", "MEDIA_DIR", "DEBUG_MODE"
    }
    updates = {k: str(v) for k, v in payload.items() if k in allowed}
    if not updates:
        return {"ok": False, "error": "no valid keys"}
    write_env(updates)
    return {"ok": True, "saved": list(updates.keys())}


@app.post("/api/run")
async def start_run(payload: dict | None = None):
    if STATE.running:
        raise HTTPException(409, "already running")
    env = read_env()
    video_name = env.get("VIDEO_PATH", "test_video.mp4")
    if (UPLOADS / video_name).exists():
        video_path = UPLOADS / video_name
    elif (ROOT / video_name).exists():
        video_path = ROOT / video_name
    else:
        raise HTTPException(400, f"video not found: {video_name}")

    project_name = (payload or {}).get("project")
    asyncio.create_task(run_pipeline(video_path, project_name))
    return {"ok": True, "video": str(video_path)}


@app.post("/api/stop")
async def stop_run():
    if not STATE.running:
        return {"ok": False, "error": "not running"}
    STATE.cancelled = True
    STATE.log_line("Stopping after current step...")
    return {"ok": True}


@app.get("/api/state")
async def get_state():
    return STATE.to_dict()


@app.get("/api/stream")
async def stream():
    async def gen():
        while True:
            d = STATE.to_dict()
            yield f"data: {json.dumps(d, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.7)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ============================================================
#  Projects
# ============================================================

@app.get("/api/projects")
async def list_projects():
    items = []
    for pdir in OUTPUT.iterdir():
        if not pdir.is_dir() or pdir.name.startswith("_"):
            continue
        pj = pdir / "project.json"
        if not pj.exists():
            continue
        try:
            data = json.loads(pj.read_text(encoding="utf-8"))
        except Exception:
            continue
        clips = data.get("clips") or []
        rendered = [c for c in clips if c.get("status") == "rendered" and c.get("file")]
        
        for c in rendered:
            fname = os.path.basename(c['file'])
            c["url"] = f"/output/{pdir.name}/{fname}"
            
        data["slug"] = pdir.name
        data["clip_count"] = len(rendered)
        data["total_bytes"] = sum(
            (pdir / os.path.basename(c["file"])).stat().st_size
            for c in rendered
            if (pdir / os.path.basename(c["file"])).exists()
        )
        data["clips"] = clips
        items.append(data)
    items.sort(key=lambda x: x.get("created", 0), reverse=True)
    return items


@app.get("/api/projects/{slug}")
async def get_project(slug: str):
    data = read_project(slug)
    if not data:
        raise HTTPException(404, "project not found")
    data["slug"] = slug
    for c in data.get("clips", []):
        if c.get("file"):
            fname = os.path.basename(c['file'])
            c["url"] = f"/output/{slug}/{fname}"
    return data


@app.patch("/api/projects/{slug}")
async def update_project_meta(slug: str, payload: dict):
    data = read_project(slug)
    if not data:
        raise HTTPException(404, "project not found")
    for k in ("title", "tags", "description", "cover_title"):
        if k in payload:
            data[k] = payload[k]
    if "cover_title" in payload:
        data["cover_title"] = str(payload.get("cover_title") or "").strip()
        data["cover_title_source"] = "manual" if data["cover_title"] else ""
    write_project(slug, data)
    return {"ok": True}


@app.patch("/api/projects/{slug}/clips/{index}")
async def update_clip_meta(slug: str, index: int, payload: dict):
    data = read_project(slug)
    if not data:
        raise HTTPException(404, "project not found")
    for cl in data.get("clips", []):
        if cl.get("index") == index:
            for k in ("part", "description", "tags"):
                if k in payload:
                    cl[k] = payload[k]
            break
    write_project(slug, data)
    return {"ok": True}


@app.delete("/api/projects/{slug}")
async def delete_project(slug: str):
    p = OUTPUT / slug
    if not p.is_dir():
        raise HTTPException(404, "project not found")
    shutil.rmtree(p)
    return {"ok": True}


# ============================================================
#  Clips (для текущего проекта на вкладке Editing)
# ============================================================

@app.get("/api/clips")
async def clips(project: str | None = None):
    if project:
        pdir = OUTPUT / slugify(project)
        if not pdir.is_dir():
            pdir = OUTPUT / project
    elif STATE.project_slug:
        pdir = OUTPUT / STATE.project_slug
    else:
        return []

    if not pdir.is_dir():
        return []

    return [
        {
            "name": p.name,
            "size": p.stat().st_size,
            "mtime": p.stat().st_mtime,
            "project": pdir.name,
            "url": f"/output/{pdir.name}/{p.name}",
        }
        for p in sorted(pdir.glob("clip_*.mp4"))
    ]


@app.delete("/api/clips")
async def clear_clips(project: str | None = None):
    if project:
        target = OUTPUT / project
    elif STATE.project_slug:
        target = OUTPUT / STATE.project_slug
    else:
        raise HTTPException(400, "specify project")

    if not target.is_dir():
        return {"ok": True, "deleted": 0}

    n = 0
    for p in target.glob("clip_*.mp4"):
        p.unlink()
        n += 1

    pj = target / "project.json"
    if pj.exists():
        try:
            data = json.loads(pj.read_text(encoding="utf-8"))
            for c in data.get("clips", []):
                c["file"] = None
                c["status"] = "pending"
                c.pop("size", None)
            pj.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    return {"ok": True, "deleted": n}
