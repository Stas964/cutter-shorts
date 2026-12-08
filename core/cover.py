"""Обложка ролика: один градиент на серию + название и номер части.

Обложка занимает ровно первый кадр (не добавляет длительности и не сдвигает
аудио/субтитры). Градиент детерминированно выбирается по сиду проекта, поэтому
все части одной серии получают одинаковый фон.
"""

from __future__ import annotations

import colorsys
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_FONT_DIRS = [
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/liberation"),
]
_FONT_CANDIDATES = [
    "ariblk.ttf",       # Arial Black
    "arialbd.ttf",      # Arial Bold
    "impact.ttf",
    "segoeuib.ttf",
    "bahnschrift.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
]
_FONT_HINTS = {
    "arial black": "ariblk.ttf",
    "arial": "arialbd.ttf",
    "impact": "impact.ttf",
    "segoe ui": "segoeuib.ttf",
    "segoe ui black": "seguibl.ttf",
    "bahnschrift": "bahnschrift.ttf",
}


def _font_path(name: str) -> Path | None:
    name = (name or "").strip()
    if name:
        p = Path(name)
        if p.is_file():
            return p
        low = name.lower()
        target = _FONT_HINTS.get(low, f"{low.replace(' ', '')}.ttf")
        for d in _FONT_DIRS:
            for cand in (target, name):
                p = d / cand
                if p.is_file():
                    return p
    for d in _FONT_DIRS:
        for cand in _FONT_CANDIDATES:
            p = d / cand
            if p.is_file():
                return p
    return None


def palette_for(seed: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Возвращает пару цветов градиента, стабильную для одного сида.

    Оттенки разнесены заметно (примерно на треть круга), а верхний цвет
    намеренно тёмный: так белый заголовок читается, а градиент не выглядит
    однотонным пятном.
    """
    rng = random.Random(f"cover-gradient::{seed}")
    h1 = rng.random()
    direction = rng.choice((-1.0, 1.0))
    h2 = (h1 + direction * rng.uniform(0.22, 0.48)) % 1.0
    s1 = rng.uniform(0.62, 0.95)
    s2 = rng.uniform(0.62, 0.95)
    v1 = rng.uniform(0.14, 0.32)
    v2 = rng.uniform(0.62, 0.92)
    return _rgb(colorsys.hsv_to_rgb(h1, s1, v1)), _rgb(colorsys.hsv_to_rgb(h2, s2, v2))


def gradient_angle_for(seed: str) -> float:
    """Направление градиента, стабильное для одного сида.

    Разные серии получают разный свет: диагональ в одном из четырёх
    направлений, без строго горизонтальных/вертикальных заливок.
    """
    rng = random.Random(f"cover-angle::{seed}")
    return round(rng.uniform(15.0, 75.0) + 90.0 * rng.randrange(4), 1)



def _rgb(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(max(0, min(255, round(c * 255))) for c in rgb)  # type: ignore[return-value]


def _gradient(width: int, height: int,
              c1: tuple[int, int, int], c2: tuple[int, int, int],
              angle: float = 32.0) -> Image.Image:
    """Диагональный градиент: считаем маленький и растягиваем (быстро и гладко)."""
    sw, sh = 96, 170
    small = Image.new("RGB", (sw, sh))
    px = small.load()
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    proj = [x * ca + y * sa for x, y in ((0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1))]
    lo, hi = min(proj), max(proj)
    span = (hi - lo) or 1.0
    for y in range(sh):
        for x in range(sw):
            t = ((x * ca + y * sa) - lo) / span
            t = max(0.0, min(1.0, t))
            px[x, y] = (
                round(c1[0] + (c2[0] - c1[0]) * t),
                round(c1[1] + (c2[1] - c1[1]) * t),
                round(c1[2] + (c2[2] - c1[2]) * t),
            )
    return small.resize((width, height), Image.Resampling.BICUBIC)


def _wrap(draw: ImageDraw.ImageDraw, text: str,
          font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = str(text or "").split()
    if not words:
        return []
    lines = [words[0]]
    for word in words[1:]:
        trial = f"{lines[-1]} {word}"
        if draw.textlength(trial, font=font) <= max_w:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def _fit(draw: ImageDraw.ImageDraw, text: str, font_file: Path | None,
         max_w: int, start: int, *, max_lines: int = 3,
         min_size: int = 36) -> tuple[ImageFont.ImageFont, list[str]]:
    size = max(min_size, int(start))
    while size > min_size:
        font = _load_font(font_file, size)
        lines = _wrap(draw, text, font, max_w)
        if len(lines) <= max_lines and all(
            draw.textlength(line, font=font) <= max_w for line in lines
        ):
            return font, lines
        size -= 4
    font = _load_font(font_file, min_size)
    return font, _wrap(draw, text, font, max_w)


def _load_font(font_file: Path | None, size: int) -> ImageFont.ImageFont:
    if font_file is not None:
        try:
            return ImageFont.truetype(str(font_file), size)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_line(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
               font: ImageFont.ImageFont, fill: tuple[int, int, int, int]) -> None:
    size = int(getattr(font, "size", 60))
    stroke = max(2, size // 18)
    # Мягкая тень + контур, чтобы текст читался на любом градиенте.
    draw.text((xy[0] + 4, xy[1] + 7), text, font=font, anchor="mm",
              fill=(0, 0, 0, 150), stroke_width=stroke, stroke_fill=(0, 0, 0, 150))
    draw.text(xy, text, font=font, anchor="mm", fill=fill,
              stroke_width=stroke, stroke_fill=(0, 0, 0, 235))


def _draw_topic(draw: ImageDraw.ImageDraw, text: str, font_file: Path | None,
                width: int, bottom: float) -> None:
    """Плашка с темой ролика прямо над заголовком, по центру.

    Это служебная подпись для тех, кто проверяет канал (например, «Reddit»),
    поэтому она ненавязчивая и не мешает заголовку.
    """
    text = " ".join(str(text or "").split())
    if not text:
        return

    size = max(20, int(width * 0.034))
    max_w = int(width * 0.62)
    font = _load_font(font_file, size)
    while size > 20 and draw.textlength(text, font=font) > max_w:
        size -= 2
        font = _load_font(font_file, size)

    tw = draw.textlength(text, font=font)
    pad_x = int(size * 0.80)
    pad_y = int(size * 0.45)
    badge_h = size + 2 * pad_y
    x0 = (width - tw) / 2 - pad_x
    x1 = (width + tw) / 2 + pad_x
    y1 = bottom
    y0 = y1 - badge_h
    draw.rounded_rectangle(
        (x0, y0, x1, y1), radius=badge_h / 2, fill=(255, 255, 255, 205),
    )
    draw.text(
        ((x0 + x1) / 2, (y0 + y1) / 2), text, font=font,
        anchor="mm", fill=(22, 22, 22, 255),
    )


def generate_cover(dest: Path, width: int, height: int, title: str, part: str,
                   colors: tuple[tuple[int, int, int], tuple[int, int, int]],
                   font_name: str = "", angle: float = 32.0,
                   topic: str = "") -> Path:
    """Рисует PNG-обложку и сохраняет в dest."""
    img = _gradient(width, height, colors[0], colors[1], angle=angle)
    draw = ImageDraw.Draw(img, "RGBA")
    font_file = _font_path(font_name)
    max_w = int(width * 0.86)

    title = (title or "").strip()
    part = (part or "").strip()

    title_font = title_lines = None
    part_font = part_lines = None
    if title:
        title_font, title_lines = _fit(
            draw, title, font_file, max_w, int(width * 0.120),
            max_lines=3, min_size=44,
        )
    if part:
        part_font, part_lines = _fit(
            draw, part, font_file, max_w, int(width * 0.080),
            max_lines=1, min_size=40,
        )

    lh_title = int(getattr(title_font, "size", 90) * 1.18) if title_lines else 0
    lh_part = int(getattr(part_font, "size", 60) * 1.18) if part_lines else 0
    title_h = lh_title * len(title_lines or [])
    part_h = lh_part * len(part_lines or [])
    gap = int(height * 0.032)
    divider_h = 10 if (title_lines and part_lines) else 0

    total_h = title_h + part_h + (2 * gap + divider_h if divider_h else 0)
    y = height * 0.44 - total_h / 2
    y = max(y, height * 0.12)

    # Плашка темы стоит вплотную над заголовком, с небольшим отступом.
    _draw_topic(draw, topic, font_file, width,
                bottom=y - int(height * 0.020))

    if title_lines:
        for i, line in enumerate(title_lines):
            _draw_line(draw, (width / 2, y + lh_title * (i + 0.5)), line,
                       title_font, (255, 255, 255, 255))
        y += title_h

    if divider_h:
        y += gap
        half = min(int(width * 0.14), 150)
        draw.rounded_rectangle(
            (width / 2 - half, y, width / 2 + half, y + divider_h),
            radius=divider_h / 2, fill=(255, 255, 255, 190),
        )
        y += divider_h + gap

    if part_lines:
        for i, line in enumerate(part_lines):
            _draw_line(draw, (width / 2, y + lh_part * (i + 0.5)), line,
                       part_font, (255, 214, 0, 255))

    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "PNG")
    return dest
