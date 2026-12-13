"""Тонкая обёртка над ffmpeg/ffprobe: запуск, измерение длительности, парсинг loudnorm,
прогресс. Никаких внешних зависимостей, только stdlib."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("cutter_shorts.ffmpeg")


class FFmpegError(RuntimeError):
    pass


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(f"{name} не найден в PATH. Установи ffmpeg и добавь в PATH.")
    return path


def has_encoder(name: str) -> bool:
    try:
        out = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-encoders"],
                             capture_output=True, text=True, check=True).stdout
        return name in out
    except Exception:
        return False


def has_filter(name: str) -> bool:
    try:
        out = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-filters"],
                             capture_output=True, text=True, check=True).stdout
        return bool(re.search(rf"\s{re.escape(name)}\s", out))
    except Exception:
        return False


_PROGRESS_RE = re.compile(r"out_time_ms=(\d+)")


def run(args: list[str], *, label: str = "ffmpeg", cwd: Path | None = None,
        loglevel: str = "error", progress=None, duration: float | None = None) -> str:
    """Запускает ffmpeg. Возвращает stderr-вывод (для парсинга loudnorm).
    ``progress`` — callback(frac: float), ``duration`` — общая длительность для расчёта frac."""
    cmd = [_bin("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", loglevel,
           "-progress", "pipe:1", *args]
    log.debug("%s: %s", label, " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    stderr_chunks: list[str] = []
    assert proc.stdout is not None and proc.stderr is not None
    for line in proc.stdout:
        m = _PROGRESS_RE.search(line)
        if m and progress and duration:
            try:
                frac = min(1.0, int(m.group(1)) / 1_000_000 / duration)
                progress(frac)
            except Exception:
                pass
    for line in proc.stderr:
        stderr_chunks.append(line)
    code = proc.wait()
    stderr = "".join(stderr_chunks)
    if code != 0:
        raise FFmpegError(f"{label} failed (code {code}):\n{stderr[-4000:]}")
    return stderr


def duration(path: str | Path) -> float:
    out = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def video_size(path: str | Path) -> tuple[int, int]:
    """Возвращает (ширина, высота) видеопотока; (0, 0) если не удалось."""
    try:
        out = subprocess.run(
            [_bin("ffprobe"), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        w, h = out.split("x")[:2]
        return int(w), int(h)
    except Exception:
        return 0, 0


_LOUDNORM_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.S)


def loudnorm_report(stderr: str) -> dict | None:
    m = _LOUDNORM_RE.search(stderr or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
