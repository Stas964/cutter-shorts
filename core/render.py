"""ffmpeg rendering: фоновый видеоряд, аудио из клипа, karaoke-субтитры, скорость, loudnorm."""

from __future__ import annotations

import logging
import random
import sys
from dataclasses import replace
from pathlib import Path

from . import ffmpeg, sfx
from .config import Settings, MediaItem, OverlayPlan
from .music import classify_music_mood

log = logging.getLogger("cutter_shorts.render")

GRADES = {"none": "", "vivid": "eq=contrast=1.06:saturation=1.20"}
GRADIENT_PALETTES = [("0x0f2027", "0x2c5364")]
MUSIC_EXT = {".mp3", ".wav"}

def _grade(settings: Settings) -> str:
    g = GRADES.get(settings.color_grade, "")
    return f",{g}" if g else ""

_PROBE_CACHE: dict[str, bool] = {}

def _encoder_works(name: str) -> bool:
    if name in _PROBE_CACHE: return _PROBE_CACHE[name]
    try:
        ffmpeg.run(["-f", "lavfi", "-i", "color=c=black:s=320x240:r=30:d=0.1",
                    "-c:v", name, "-frames:v", "1", "-f", "null", "-"], label=f"probe {name}", loglevel="error")
        _PROBE_CACHE[name] = True
    except Exception:
        _PROBE_CACHE[name] = False
    return _PROBE_CACHE[name]

def _encode_args(settings: Settings, final: bool) -> list[str]:
    if not final:
        return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-pix_fmt", "yuv420p"]
    enc = settings.video_encoder
    if enc == "auto":
        candidates = ["h264_nvenc", "h264_amf", "libx264"]
        enc = next((c for c in candidates if ffmpeg.has_encoder(c) and _encoder_works(c)), "libx264")
    if enc == "h264_nvenc":
        return ["-c:v", enc, "-preset", "p5", "-rc", "vbr", "-cq", str(settings.crf), "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p"]
    if enc == "h264_amf":
        return ["-c:v", enc, "-usage", "transcoding", "-quality", "balanced", "-rc", "cqp",
                "-qp_i", str(settings.crf), "-qp_p", str(settings.crf), "-qp_b", str(settings.crf),
                "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p", "-g", str(settings.fps * 2)]
    return ["-c:v", "libx264", "-preset", settings.preset, "-crf", str(settings.crf), "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(settings.fps * 2)]

def extract_clip(video: Path, start: float, end: float, dest: Path) -> Path:
    seek_before = max(0.0, start - 0.5)
    precise = start - seek_before
    dur = max(0.0, end - start)
    ffmpeg.run(["-ss", f"{seek_before:.3f}", "-i", str(video), "-ss", f"{precise:.3f}", "-t", f"{dur:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", str(dest)],
               label=f"extract {start:.1f}-{end:.1f}")
    return dest

def _atempo_filter(speed: float) -> str:
    if speed is None or speed <= 0 or abs(speed - 1.0) < 1e-6: return ""
    s = speed; parts = []
    while s > 2.0: parts.append("atempo=2.0"); s /= 2.0
    while s < 0.5: parts.append("atempo=0.5"); s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)

def make_vertical_and_subs(clip: Path, attention: Path, media_list: list[Path],
                           ass: Path | None, out: Path, settings: Settings, work: Path,
                           hook_sec: float = 2.5, hook_time: float | None = None,
                           hook_dur: float = 0.0, hook_pause: float = 0.0) -> Path:
    W, H, F = settings.width, settings.height, settings.fps
    speed = settings.voice_speed
    if not media_list: raise ValueError("media_list пуст")

    inputs = ["-i", str(Path(clip).resolve()), "-i", str(Path(attention).resolve())]
    for p in media_list: inputs += ["-i", str(Path(p).resolve())]

    n_media = len(media_list)
    parts = []

    # 1. Фоновое видео
    parts.append(f"[1:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps={F},trim=duration={hook_sec:.3f},setpts=PTS-STARTPTS,format=yuv420p[hook]")
    for j in range(n_media):
        parts.append(f"[{j + 2}:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps={F},format=yuv420p[m{j}]")
    
    media_in = "".join(f"[m{j}]" for j in range(n_media))
    media_label = "mediacat" if n_media > 1 else "m0"
    if n_media > 1: parts.append(f"{media_in}concat=n={n_media}:v=1:a=0[mediacat]")
    parts.append(f"[hook][{media_label}]concat=n=2:v=1:a=0[bgcat]")
    bg_label = "bgcat"

    # 2. Аудио (хук + настраиваемая пауза + основная история)
    audio_label = "[audio_out]"
    hook_pause = max(0.0, float(hook_pause or 0.0))
    atempo = _atempo_filter(speed)
    loudnorm = f"loudnorm=I={settings.loudness_lufs}:TP=-1.5:LRA=11"
    af_chain = f"{atempo},{loudnorm}" if atempo else loudnorm
    # Приводим все три потока к одному формату, иначе concat может упасть
    # на mono/44.1 kHz исходнике.
    afmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"

    if hook_time is not None and hook_time >= 0:
        real_hook_dur = hook_dur if hook_dur > 0 else 2.5
        clip_dur = ffmpeg.duration(clip)
        # Пауза задаётся в секундах ФИНАЛЬНОГО видео. atempo применяется ко
        # всему собранному аудио, поэтому в исходном времени её надо растянуть
        # на speed — тогда после ускорения получится ровно hook_pause.
        pause_src = hook_pause * (speed if speed and speed > 0 else 1.0)

        # Собираем только аудио (без видеопотока story_v)
        parts.append(
            f"[0:a]atrim=start={hook_time:.3f}:duration={real_hook_dur:.3f},"
            f"asetpts=PTS-STARTPTS,{afmt}[story_hook_a]"
        )
        if pause_src > 0:
            parts.append(
                f"anullsrc=r=48000:cl=stereo,atrim=duration={pause_src:.3f},"
                f"asetpts=PTS-STARTPTS,{afmt}[hook_pause]"
            )
        parts.append(
            f"[0:a]atrim=start=0:duration={clip_dur:.3f},"
            f"asetpts=PTS-STARTPTS,{afmt}[story_main_a]"
        )
        if pause_src > 0:
            parts.append(
                "[story_hook_a][hook_pause][story_main_a]"
                "concat=n=3:v=0:a=1[story_a_raw]"
            )
        else:
            parts.append(
                "[story_hook_a][story_main_a]concat=n=2:v=0:a=1[story_a_raw]"
            )
        parts.append(f"[story_a_raw]{af_chain}[audio_out]")
    else:
        parts.append(f"[0:a]{af_chain}[audio_out]")

    # 3. Субтитры на фоне
    if ass is not None: 
        parts.append(f"[{bg_label}]ass={Path(ass).name},format=yuv420p[vout]")
    else: 
        parts.append(f"[{bg_label}]format=yuv420p[vout]")

    filter_complex = ";".join(parts)

    def run_with(enc_args: list[str], label: str) -> None:
        ffmpeg.run([*inputs, "-filter_complex", filter_complex, "-map", "[vout]", "-map", audio_label,
                    "-shortest", *enc_args, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(Path(out).resolve())], label=label, cwd=work)

    enc = _encode_args(settings, final=True)
    try: run_with(enc, "bg + karaoke")
    except ffmpeg.FFmpegError:
        if enc[1] == "libx264": raise
        log.warning("Encoder failed; libx264")
        run_with(_encode_args(replace(settings, video_encoder="libx264"), final=True), "bg + karaoke (libx264)")
    return out

def _ass_time(sec: float) -> str:
    sec = max(0.0, sec); h = int(sec // 3600); m = int((sec % 3600) // 60); s = sec % 60
    return f"{h}:{m:02}:{s:05.2f}"

def _ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")

def _collect_region_words(transcript: dict, region_start: float, region_end: float,
                          time_scale: float, time_offset: float) -> list[dict]:
    """Слова из [region_start, region_end], переведённые на таймлайн выхода."""
    out: list[dict] = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words") or []:
            try:
                ws, we = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if we <= region_start or ws >= region_end:
                continue
            ws = (max(ws, region_start) - region_start) * time_scale + time_offset
            we = (min(we, region_end) - region_start) * time_scale + time_offset
            if we > ws:
                out.append({"start": ws, "end": we, "text": str(w.get("text", "")).strip()})
    out.sort(key=lambda x: x["start"])
    return out


def _append_caption_events(lines: list[str], words: list[dict],
                           max_words_per_line: int, highlight_color: str) -> None:
    for i in range(0, len(words), max_words_per_line):
        chunk = words[i:i + max_words_per_line]
        for j, cur in enumerate(chunk):
            ev_start = cur["start"]
            ev_end = chunk[j + 1]["start"] if j + 1 < len(chunk) else cur["end"] + 0.05
            if ev_end <= ev_start:
                ev_end = ev_start + 0.1

            parts = []
            for k, w in enumerate(chunk):
                word_txt = _ass_escape(w["text"])
                if k == j:
                    parts.append(f"{{\\c{highlight_color}\\b1}}{word_txt}{{\\r}}")
                else:
                    parts.append(word_txt)
            lines.append(
                f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},Default,,0,0,0,,{' '.join(parts)}"
            )


def ass_for_clip(transcript: dict, start: float, end: float, dest: Path,
                 *, max_words_per_line: int = 4, font_size: int = 64, margin_v: int = 200,
                 highlight_color: str = "&H0000FFFF", base_color: str = "&H00FFFFFF",
                 font_name: str = "Arial", time_scale: float = 1.0, time_offset: float = 0.0,
                 hook_start: float | None = None, hook_dur: float = 0.0) -> Path:
    """Генерирует ASS.

    time_offset сдвигает субтитры основной истории (для синхронизации с хуком).
    hook_start/hook_dur задают фрагмент-хук в координатах клипа: его слова
    подписываются в самом начале (0..hook_dur/time_scale), чтобы хук тоже был
    с субтитрами, а основная история шла после него.
    """
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{font_size},{base_color},{highlight_color},&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,4,2,2,40,40,{margin_v},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]

    # 1. Хук в начале (в исходном времени видео: start + hook_start)
    if hook_start is not None and hook_dur > 0:
        hook_abs_start = start + hook_start
        hook_words = _collect_region_words(
            transcript, hook_abs_start, hook_abs_start + hook_dur, time_scale, 0.0,
        )
        _append_caption_events(lines, hook_words, max_words_per_line, highlight_color)

    # 2. Основная история — в хронологическом порядке, со сдвигом на длину хука
    story_words = _collect_region_words(transcript, start, end, time_scale, time_offset)
    _append_caption_events(lines, story_words, max_words_per_line, highlight_color)

    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest

def _resolve_hook(clip: dict, start: float, end: float) -> tuple[float | None, float]:
    """Возвращает (смещение_хука_от_начала_клипа, длительность_хука).

    hook_time_rel — новый, уже относительный таймкод. Для старых кэшей, где
    сохранён только абсолютный hook_time, пересчитываем его от начала клипа.
    Именно отсутствие этого пересчёта раньше ломало хук на всех клипах,
    кроме первого: atrim получал абсолютное время, которого нет в raw-клипе.
    """
    total = end - start
    if total <= 0:
        return None, 0.0

    hook_dur = float(clip.get("hook_dur") or 0.0)
    hook_rel = clip.get("hook_time_rel")

    if hook_rel is None:
        raw_hook = clip.get("hook_time")
        if raw_hook is not None:
            hook_rel = float(raw_hook) - start
    if hook_rel is None:
        return None, 0.0

    try:
        hook_rel = float(hook_rel)
    except (TypeError, ValueError):
        return None, 0.0

    if hook_rel < -0.001 or hook_rel >= total:
        return None, 0.0

    hook_rel = max(0.0, hook_rel)
    hook_dur = min(hook_dur, total - hook_rel)
    if hook_dur <= 0.05:
        return None, 0.0

    return hook_rel, hook_dur


def render_clip(video: Path, clip: dict, transcript: dict, out: Path, work: Path,
                settings: Settings, *, attention: Path | None = None, media: list[Path] | None = None,
                with_subtitles: bool = True, hook_sec: float = 2.5,
                hook_pause: float = 0.0) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    start = float(clip["start"]); end = float(clip["end"])
    raw = work / "raw.mp4"
    extract_clip(video, start, end, raw)
    if not attention or not media: raise ValueError("нужны attention и media")

    hook_time, hook_dur = _resolve_hook(clip, start, end)
    speed = settings.voice_speed if settings.voice_speed > 0 else 1.0
    hook_pause = max(0.0, float(hook_pause or 0.0))

    ass = None
    if with_subtitles:
        # Основная история начинается после хука и паузы (в финальном времени).
        actual_offset = (hook_dur / speed) + hook_pause if hook_time is not None else 0.0
        ass = ass_for_clip(transcript, start, end, work / "subs.ass",
                           max_words_per_line=settings.subs_max_words_per_line,
                           font_size=settings.subs_font_size, margin_v=settings.subs_margin_v,
                           highlight_color=settings.subs_highlight_color, base_color=settings.subs_base_color,
                           font_name=settings.subs_font, time_scale=1.0 / speed, time_offset=actual_offset,
                           hook_start=hook_time, hook_dur=hook_dur)
    
    return make_vertical_and_subs(raw, attention, media, ass, out, settings, work,
                                  hook_sec=hook_sec, hook_time=hook_time, hook_dur=hook_dur,
                                  hook_pause=hook_pause)
