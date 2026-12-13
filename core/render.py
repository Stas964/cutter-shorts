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
MUSIC_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}

# Синхронно с core.LLM.HOOK_MIN_OFFSET_SEC: хук, который начинается в самом
# начале клипа, дублирует первые секунды серии и поэтому не используется.
HOOK_MIN_OFFSET_SEC = 1.0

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
                           hook_dur: float = 0.0, hook_pause: float = 0.0,
                           music: Path | None = None, cover: Path | None = None) -> Path:
    W, H, F = settings.width, settings.height, settings.fps
    speed = settings.voice_speed
    if not media_list: raise ValueError("media_list пуст")

    inputs = ["-i", str(Path(clip).resolve()), "-i", str(Path(attention).resolve())]
    for p in media_list: inputs += ["-i", str(Path(p).resolve())]

    n_media = len(media_list)
    # Индексы входов: clip=0, attention=1, media=2..2+n_media-1, затем music/cover.
    input_count = 2 + n_media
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

    # 1b. Сплит-экран: верхнюю часть кадра занимает оригинальная видеодорожка,
    # снизу остаётся фон. Верхний трек повторяет монтаж звука: хук, пауза,
    # основная история — поэтому картинка не расходится с речью.
    if settings.split_screen:
        eff_speed = speed if speed and speed > 0 else 1.0
        split_clip_dur = ffmpeg.duration(clip)
        # Верх — сам оригинал во всю ширину (его натуральная высота), но не
        # больше доли SPLIT_RATIO: вертикальный источник тогда не съест весь кадр.
        src_w, src_h = ffmpeg.video_size(clip)
        cap_h = int(round(H * max(0.2, min(0.8, settings.split_ratio))))
        natural_h = int(round(W * src_h / src_w)) if src_w and src_h else cap_h
        top_h = min(natural_h, cap_h) if natural_h > 0 else cap_h
        top_h = max(2, min(H - 2, top_h)) // 2 * 2

        if hook_time is not None and hook_time >= 0:
            real_hook_dur = hook_dur if hook_dur > 0 else 2.5
            top_pause = max(0.0, float(hook_pause or 0.0))
            parts.append(
                f"[0:v]trim=start={hook_time:.3f}:duration={real_hook_dur:.3f},"
                f"setpts=PTS-STARTPTS,setpts=PTS/{eff_speed:.6f}[top_hook]"
            )
            top_hook_label = "top_hook"
            if top_pause > 0:
                parts.append(
                    f"[top_hook]tpad=stop_mode=clone:stop_duration={top_pause:.3f}[top_hook_p]"
                )
                top_hook_label = "top_hook_p"
            parts.append(
                f"[0:v]trim=start=0:duration={split_clip_dur:.3f},"
                f"setpts=PTS-STARTPTS,setpts=PTS/{eff_speed:.6f}[top_main]"
            )
            parts.append(
                f"[{top_hook_label}][top_main]concat=n=2:v=1:a=0[topcat]"
            )
        else:
            parts.append(
                f"[0:v]trim=start=0:duration={split_clip_dur:.3f},"
                f"setpts=PTS-STARTPTS,setpts=PTS/{eff_speed:.6f}[topcat]"
            )

        # Оригинал вписываем целиком, без обрезки. Если он занимает всю ширину
        # (обычный 16:9), верхняя область ровно равна ему. Высокий источник
        # упирается в SPLIT_RATIO и центрируется на прозрачной подложке.
        if src_w and src_h and natural_h <= cap_h:
            parts.append(
                f"[topcat]scale={W}:{top_h}:flags=lanczos,setsar=1,"
                f"fps={F},format=yuv420p[topv]"
            )
        elif src_w and src_h:
            fit = min(W / src_w, top_h / src_h)
            fit_w = max(2, int(src_w * fit) // 2 * 2)
            fit_h = max(2, int(src_h * fit) // 2 * 2)
            fit_w = min(fit_w, W)
            fit_h = min(fit_h, top_h)
            pad_x = (W - fit_w) // 2
            pad_y = (top_h - fit_h) // 2
            parts.append(
                f"[topcat]scale={fit_w}:{fit_h}:flags=lanczos,setsar=1,"
                f"fps={F},format=rgba,"
                f"pad={W}:{top_h}:{pad_x}:{pad_y}:color=0x00000000[topv]"
            )
        else:
            # Размер источника неизвестен — заполняем область с обрезкой.
            parts.append(
                f"[topcat]scale={W}:{top_h}:force_original_aspect_ratio=increase:"
                f"flags=lanczos,crop={W}:{top_h},setsar=1,fps={F},"
                f"format=yuv420p[topv]"
            )
        parts.append(
            f"[{bg_label}][topv]overlay=0:0:eof_action=pass:format=auto,"
            f"format=yuv420p[splitv]"
        )
        bg_label = "splitv"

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

    # 2b. Фоновая музыка (один трек на всё видео). Микшируем ПОСЛЕ loudnorm
    # голоса, чтобы музыка не влияла на нормализацию громкости речи.
    music_vol = max(0.0, min(1.0, float(settings.music_volume or 0.0)))
    if music is not None and music_vol > 0:
        eff_speed = speed if speed and speed > 0 else 1.0
        clip_dur = ffmpeg.duration(clip)
        has_hook = hook_time is not None and hook_time >= 0
        real_hook_dur = (hook_dur if hook_dur > 0 else 2.5) if has_hook else 0.0
        total_dur = (real_hook_dur + clip_dur) / eff_speed
        if has_hook:
            total_dur += hook_pause
        total_dur = max(0.5, total_dur)

        music_idx = input_count
        inputs += ["-stream_loop", "-1", "-i", str(Path(music).resolve())]
        input_count += 1

        fade_in, fade_out = 0.4, 0.6
        fade_out_st = max(0.0, total_dur - fade_out)
        parts.append(
            f"[{music_idx}:a]atrim=duration={total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"{afmt},volume={music_vol:.3f},"
            f"afade=t=in:st=0:d={fade_in:.2f},"
            f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.2f}[music_raw]"
        )
        if settings.music_ducking:
            # Голос отдаём и в микс, и в sidechain: под речью музыка тише,
            # в паузах (в т.ч. после хука) снова поднимается.
            parts.append(f"{audio_label}{afmt},asplit=2[voice_mix][voice_sc]")
            parts.append(
                "[music_raw][voice_sc]sidechaincompress="
                "threshold=0.05:ratio=8:attack=10:release=300[music_duck]"
            )
            parts.append(
                "[voice_mix][music_duck]amix=inputs=2:duration=first:normalize=0,"
                "alimiter=limit=0.95:level=0[audio_music]"
            )
        else:
            parts.append(f"{audio_label}{afmt}[voice_fmt]")
            parts.append(
                "[voice_fmt][music_raw]amix=inputs=2:duration=first:normalize=0,"
                "alimiter=limit=0.95:level=0[audio_music]"
            )
        audio_label = "[audio_music]"
        log.info("Music: %s vol=%.2f ducking=%s", Path(music).name,
                 music_vol, settings.music_ducking)

    # 3. Субтитры на фоне
    if ass is not None:
        base = f"[{bg_label}]ass={Path(ass).name},format=yuv420p"
    else:
        base = f"[{bg_label}]format=yuv420p"

    # 4. Обложка: подменяем ровно первый кадр, не меняя длительность и звук.
    cover_idx = None
    if cover is not None:
        cover_idx = input_count
        inputs += ["-i", str(Path(cover).resolve())]
        input_count += 1

    if cover_idx is not None:
        parts.append(f"{base}[vbase]")
        parts.append(f"[{cover_idx}:v]scale={W}:{H},setsar=1,format=rgba[coverv]")
        parts.append(
            f"[vbase][coverv]overlay=0:0:eof_action=pass:"
            f"enable='lt(t,{1.0 / F:.6f})',format=yuv420p[vout]"
        )
    else:
        parts.append(f"{base}[vout]")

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


def _reveal_tags(highlight_color: str, animation: str, strong: bool,
                 dur: float) -> str:
    """ASS-теги для слова, которое произносится прямо сейчас.

    Слово появляется по мере произношения: сначала оно прозрачное, затем
    проявляется и (в режиме pop) слегка «выстреливает» масштабом. Для хука
    анимация заметно сильнее — с масштабом от 0 и лёгким поворотом.
    """
    tags = f"\\c{highlight_color}\\b1"
    if animation == "none":
        return tags

    fade_ms = max(20, min(90, int(max(0.01, dur) * 1000 * 0.45)))
    tags += f"\\alpha&HFF&\\t(0,{fade_ms},\\alpha&H00&)"

    if animation == "pop":
        if strong:
            tags += (
                "\\fscx0\\fscy0\\frz-7"
                "\\t(0,110,\\fscx120\\fscy120\\frz0)"
                "\\t(110,200,\\fscx100\\fscy100)"
            )
        else:
            tags += (
                "\\fscx86\\fscy86"
                f"\\t(0,{fade_ms},\\fscx106\\fscy106)"
                f"\\t({fade_ms},{fade_ms + 70},\\fscx100\\fscy100)"
            )
    return tags


def _append_caption_events(lines: list[str], words: list[dict],
                           max_words_per_line: int, highlight_color: str,
                           *, style: str = "Default",
                           animation: str = "pop",
                           strong: bool = False) -> None:
    """Добавляет пословные события с прогрессивным появлением.

    В каждом событии показана вся строка, но будущие слова прозрачны, поэтому
    строка не «прыгает» при появлении очередного слова. Текущее слово
    подсвечивается и анимируется, уже произнесённые остаются обычными.
    """
    animation = (animation or "pop").strip().lower()
    if animation not in {"pop", "fade", "none"}:
        animation = "pop"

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
                if k < j:
                    # Уже произнесённое слово — обычный цвет стиля.
                    parts.append(word_txt)
                elif k == j:
                    tags = _reveal_tags(
                        highlight_color, animation, strong, ev_end - ev_start
                    )
                    parts.append(f"{{{tags}}}{word_txt}{{\\r}}")
                else:
                    # Будущее слово не видно, но занимает место в строке.
                    parts.append(f"{{\\alpha&HFF&}}{word_txt}{{\\r}}")
            lines.append(
                f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},"
                f"{style},,0,0,0,,{' '.join(parts)}"
            )


def ass_for_clip(transcript: dict, start: float, end: float, dest: Path,
                 *, max_words_per_line: int = 4, font_size: int = 64, margin_v: int = 200,
                 highlight_color: str = "&H0000FFFF", base_color: str = "&H00FFFFFF",
                 font_name: str = "Arial", time_scale: float = 1.0, time_offset: float = 0.0,
                 hook_start: float | None = None, hook_dur: float = 0.0,
                 animation: str = "pop", outline: int = 4,
                 shadow: int = 2) -> Path:
    """Генерирует ASS.

    time_offset сдвигает субтитры основной истории (для синхронизации с хуком).
    hook_start/hook_dur задают фрагмент-хук в координатах клипа: его слова
    подписываются в самом начале (0..hook_dur/time_scale), чтобы хук тоже был
    с субтитрами, а основная история шла после него.

    Шрифт, размер, цвета, обводка, тень, анимация и разбивка на строки у хука
    и основной истории общие. Отличаются только позиция (хук по центру),
    жирность и сила pop.
    """
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{font_size},{base_color},{highlight_color},&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{outline},{shadow},2,40,40,{margin_v},1",
        f"Style: Hook,{font_name},{font_size},{base_color},{highlight_color},&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,{outline},{shadow},5,40,40,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]

    # 1. Хук в начале (в исходном времени видео: start + hook_start).
    #    Разбивка на строки — та же, что у основной истории.
    if hook_start is not None and hook_dur > 0:
        hook_abs_start = start + hook_start
        hook_words = _collect_region_words(
            transcript, hook_abs_start, hook_abs_start + hook_dur, time_scale, 0.0,
        )
        _append_caption_events(
            lines, hook_words, max_words_per_line, highlight_color,
            style="Hook", animation=animation, strong=True,
        )

    # 2. Основная история — в хронологическом порядке, со сдвигом на длину хука
    story_words = _collect_region_words(transcript, start, end, time_scale, time_offset)
    _append_caption_events(
        lines, story_words, max_words_per_line, highlight_color,
        style="Default", animation=animation, strong=False,
    )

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
    if hook_rel < HOOK_MIN_OFFSET_SEC:
        # Хук = самое начало серии: он лишь повторит первые секунды.
        return None, 0.0
    hook_dur = min(hook_dur, total - hook_rel)
    if hook_dur <= 0.05:
        return None, 0.0

    return hook_rel, hook_dur


def render_clip(video: Path, clip: dict, transcript: dict, out: Path, work: Path,
                settings: Settings, *, attention: Path | None = None, media: list[Path] | None = None,
                with_subtitles: bool = True, hook_sec: float = 2.5,
                hook_pause: float = 0.0, music: Path | None = None,
                cover: Path | None = None, hook_enabled: bool = True) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    start = float(clip["start"]); end = float(clip["end"])
    raw = work / "raw.mp4"
    extract_clip(video, start, end, raw)
    if not attention or not media: raise ValueError("нужны attention и media")

    hook_time, hook_dur = _resolve_hook(clip, start, end) if hook_enabled else (None, 0.0)
    speed = settings.voice_speed if settings.voice_speed > 0 else 1.0
    hook_pause = max(0.0, float(hook_pause or 0.0))

    ass = None
    if with_subtitles:
        # Основная история начинается после хука и паузы (в финальном времени).
        actual_offset = (hook_dur / speed) + hook_pause if hook_time is not None else 0.0
        ass = ass_for_clip(
            transcript, start, end, work / "subs.ass",
            max_words_per_line=settings.subs_max_words_per_line,
            font_size=settings.subs_font_size, margin_v=settings.subs_margin_v,
            highlight_color=settings.subs_highlight_color,
            base_color=settings.subs_base_color,
            font_name=settings.subs_font,
            time_scale=1.0 / speed, time_offset=actual_offset,
            hook_start=hook_time, hook_dur=hook_dur,
            animation=settings.subs_animation,
            outline=settings.subs_outline,
            shadow=settings.subs_shadow,
        )
    
    return make_vertical_and_subs(raw, attention, media, ass, out, settings, work,
                                  hook_sec=hook_sec, hook_time=hook_time, hook_dur=hook_dur,
                                  hook_pause=hook_pause, music=music, cover=cover)
