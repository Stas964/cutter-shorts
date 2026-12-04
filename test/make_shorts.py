"""
Пайплайн: видео → транскрипт (Vosk) → главы (LLM) → рендер.
Видеоряд: [attention-хук] + [media-цепочка]; аудио — из оригинального клипа.
Без промежуточных JSON. Настройки — в .env.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).parent / ".env")


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


# ============================== НАСТРОЙКА ==============================

VIDEO_PATH = Path(_env_str("VIDEO_PATH", "test_video.mp4"))
ATTENTION_DIR = Path(_env_str("ATTENTION_DIR", "backgrounds/attention"))
MEDIA_DIR = Path(_env_str("MEDIA_DIR", "backgrounds/media"))
BACKGROUND_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
OUTPUT_DIR = Path(_env_str("OUTPUT_DIR", "output"))
WORK_DIR = Path(_env_str("WORK_DIR", "output/work"))

VOSK_MODEL_PATH = Path(_env_str("VOSK_MODEL_PATH", "vosk-model-small-ru-0.22"))
VOSK_SAMPLE_RATE = _env_int("VOSK_SAMPLE_RATE", 16000)
VOSK_NUM_THREADS = _env_int("VOSK_NUM_THREADS", 4)

LLM_BASE_URL = _env_str("LLM_BASE_URL", "http://26.217.1.47:1234/v1")
LLM_API_KEY = _env_str("LLM_API_KEY", "lm-studio")
LLM_MODEL = _env_str("LLM_MODEL", "local-model")
LLM_TIMEOUT = _env_int("LLM_TIMEOUT", 600)

WIDTH = _env_int("WIDTH", 1080)
HEIGHT = _env_int("HEIGHT", 1920)
FPS = _env_int("FPS", 30)
VIDEO_ENCODER = _env_str("VIDEO_ENCODER", "h264_amf")
CRF = _env_int("CRF", 22)
PRESET = _env_str("PRESET", "veryfast")
LOUDNESS_LUFS = _env_float("LOUDNESS_LUFS", -14.0)
VOICE_SPEED = _env_float("VOICE_SPEED", 1.0)

HOOK_SEC = _env_float("HOOK_SEC", 2.5)

WITH_SUBTITLES = _env_bool("WITH_SUBTITLES", True)
SUBS_FONT = _env_str("SUBS_FONT", "Arial")
SUBS_FONT_SIZE = _env_int("SUBS_FONT_SIZE", 64)
SUBS_MARGIN_V = _env_int("SUBS_MARGIN_V", 200)
SUBS_MAX_WORDS_PER_LINE = _env_int("SUBS_MAX_WORDS_PER_LINE", 4)
SUBS_HIGHLIGHT_COLOR = _env_str("SUBS_HIGHLIGHT_COLOR", "&H0000FFFF")
SUBS_BASE_COLOR = _env_str("SUBS_BASE_COLOR", "&H00FFFFFF")

SKIP_ADS = _env_bool("SKIP_ADS", True)
CLEAN_WORK_DIR = _env_bool("CLEAN_WORK_DIR", True)
CLEAN_OUTPUT = _env_bool("CLEAN_OUTPUT", True)

_bg_seed_raw = os.environ.get("BG_SEED", "").strip()
BG_SEED = int(_bg_seed_raw) if _bg_seed_raw else None

# =======================================================================


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _bg_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def _pick_one(directory: Path, rng: random.Random) -> Path:
    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in BACKGROUND_EXT)
    if not files:
        raise FileNotFoundError(f"В {directory} нет видео")
    return rng.choice(files)


def pick_media_list(media_dir: Path, need_sec: float, rng: random.Random) -> list[Path]:
    """Случайные фоны из media_dir, пока суммарно не покроют need_sec (+2с)."""
    files = sorted(p for p in media_dir.rglob("*") if p.suffix.lower() in BACKGROUND_EXT)
    if not files:
        raise FileNotFoundError(f"В {media_dir} нет видео")
    rng.shuffle(files)
    out, total, i = [], 0.0, 0
    while total < need_sec + 2.0:
        p = files[i % len(files)]
        i += 1
        d = _bg_duration(p)
        if d <= 0.1:
            continue
        out.append(p)
        total += d
    return out


def step_transcribe(video: Path) -> dict:
    log("STT: транскрибируем...")
    import core.STT as stt
    stt.MODEL_PATH = str(VOSK_MODEL_PATH)
    stt.SAMPLE_RATE = VOSK_SAMPLE_RATE
    stt.NUM_THREADS = VOSK_NUM_THREADS
    transcript = stt.transcribe(str(video))
    transcript = stt.align_words(transcript)
    log(f"STT: готово, сегментов: {len(transcript['segments'])}")
    return transcript


def step_split(transcript: dict) -> list:
    log("LLM: делим на главы...")
    import core.LLM as llm
    llm.LLM_BASE_URL = LLM_BASE_URL
    llm.LLM_API_KEY = LLM_API_KEY
    llm.LLM_MODEL = LLM_MODEL
    llm.REQUEST_TIMEOUT = LLM_TIMEOUT
    llm._client = None

    clips = llm.split_into_clips(transcript)
    log(f"LLM: готово, глав: {len(clips)}")
    for i, c in enumerate(clips, 1):
        tag = " [SKIP]" if c.get("skip") else ""
        log(f"  {i}. {c['start']:.1f}-{c['end']:.1f} ({c['duration']:.1f}s){tag} — {c.get('reason','')}")
    return clips


def step_render(video: Path, transcript: dict, clips: list) -> list[Path]:
    from core.config import Settings
    from core.render import render_clip

    settings = Settings(
        width=WIDTH, height=HEIGHT, fps=FPS,
        video_encoder=VIDEO_ENCODER, preset=PRESET, crf=CRF,
        loudness_lufs=LOUDNESS_LUFS,
        voice_speed=VOICE_SPEED,
        subs_font=SUBS_FONT,
        subs_font_size=SUBS_FONT_SIZE,
        subs_margin_v=SUBS_MARGIN_V,
        subs_max_words_per_line=SUBS_MAX_WORDS_PER_LINE,
        subs_highlight_color=SUBS_HIGHLIGHT_COLOR,
        subs_base_color=SUBS_BASE_COLOR,
    )

    total = len(clips)
    skipped = sum(1 for c in clips if c.get("skip"))
    render_list = [c for c in clips if not (SKIP_ADS and c.get("skip"))]
    log(f"Рендер: всего {total}, skip=true: {skipped}, к рендеру: {len(render_list)} (SKIP_ADS={SKIP_ADS})")

    rng = random.Random(BG_SEED)
    outputs: list[Path] = []
    t0 = time.time()

    for idx, clip in enumerate(clips, 1):
        if SKIP_ADS and clip.get("skip"):
            log(f"[{idx}/{total}] SKIP (реклама) {clip['start']:.1f}-{clip['end']:.1f}")
            continue

        out = OUTPUT_DIR / f"clip_{idx:03d}.mp4"
        work = WORK_DIR / f"clip_{idx:03d}"
        work.mkdir(parents=True, exist_ok=True)

        attention = _pick_one(ATTENTION_DIR, rng)
        need_media = max(1.0, clip["duration"] - HOOK_SEC)
        media = pick_media_list(MEDIA_DIR, need_sec=need_media, rng=rng)
        extra = f" +{len(media) - 1}" if len(media) > 1 else ""
        log(f"[{idx}/{total}] {clip['start']:.1f}-{clip['end']:.1f} "
            f"({clip['duration']:.1f}s) hook={attention.name} media={media[0].name}{extra} → {out.name}")
        try:
            render_clip(
                video, clip, transcript, out, work, settings,
                attention=attention, media=media,
                with_subtitles=WITH_SUBTITLES, hook_sec=HOOK_SEC,
            )
            outputs.append(out)
        except Exception as e:
            log(f"  ОШИБКА: {type(e).__name__}: {e}")
            continue

    dt = time.time() - t0
    log(f"Рендер: готово {len(outputs)}/{len(render_list)} за {dt:.1f} сек")
    return outputs


def main():
    t_start = time.time()

    if not VIDEO_PATH.exists():
        log(f"Нет видео: {VIDEO_PATH}"); sys.exit(1)
    if not VOSK_MODEL_PATH.exists():
        log(f"Нет модели Vosk: {VOSK_MODEL_PATH}"); sys.exit(1)

    for d, name in ((ATTENTION_DIR, "attention"), (MEDIA_DIR, "media")):
        if not d.is_dir():
            log(f"Нет папки {name}: {d}"); sys.exit(1)
        if not [p for p in d.rglob("*") if p.suffix.lower() in BACKGROUND_EXT]:
            log(f"В {d} нет видео"); sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    if CLEAN_WORK_DIR:
        import shutil
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)

    if CLEAN_OUTPUT:
        for old in OUTPUT_DIR.glob("clip_*.mp4"):
            old.unlink()
        log("Output: старые clip_*.mp4 удалены")

    att_count = len([p for p in ATTENTION_DIR.rglob("*") if p.suffix.lower() in BACKGROUND_EXT])
    med_count = len([p for p in MEDIA_DIR.rglob("*") if p.suffix.lower() in BACKGROUND_EXT])

    log(f"Видео:      {VIDEO_PATH.name}")
    log(f"Attention:  {ATTENTION_DIR} ({att_count} файлов)")
    log(f"Media:      {MEDIA_DIR} ({med_count} файлов)")
    log(f"Выход:      {OUTPUT_DIR}")
    log(f"Разрешение: {WIDTH}x{HEIGHT} @ {FPS}fps, encoder={VIDEO_ENCODER}")
    log(f"Скорость:   x{VOICE_SPEED} (только аудио)")
    log(f"Хук:        {HOOK_SEC}s")
    log(f"Субтитры:   {WITH_SUBTITLES}")
    log("")

    transcript = step_transcribe(VIDEO_PATH)
    clips = step_split(transcript)
    outputs = step_render(VIDEO_PATH, transcript, clips)

    dt = time.time() - t_start
    log("")
    log(f"ГОТОВО за {dt / 60:.1f} мин. Клипов: {len(outputs)}")
    for p in outputs:
        log(f"  {p.name}  ({p.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
