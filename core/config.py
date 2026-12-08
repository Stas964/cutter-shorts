"""Конфигурация и простые дата-классы."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    width: int = 1080
    height: int = 1920
    fps: int = 30

    color_grade: str = "none"
    video_encoder: str = "auto"
    preset: str = "medium"
    crf: int = 20

    transition: str = "none"
    transition_seconds: float = 0.0

    loudness_lufs: float = -14.0
    voice_speed: float = 1.0

    music_volume: float = 0.0
    music_ducking: bool = True
    music_dir: str = ""
    music_file: str = ""

    voice_enhance: bool = True
    sound_effects: bool = False
    sfx_volume: float = 0.0

    progress_bar: bool = False
    ken_burns: bool = True

    subs_font: str = "Arial"
    subs_font_size: int = 64
    subs_margin_v: int = 200
    subs_max_words_per_line: int = 4
    subs_highlight_color: str = "&H0000FFFF"
    subs_base_color: str = "&H00FFFFFF"
    subs_animation: str = "pop"

    # Обложка (первый кадр): один градиент на всю серию.
    cover_enabled: bool = True
    cover_title: str = ""  # пусто = LLM придумает название
    cover_title_llm: bool = True
    cover_title_max_words: int = 4
    cover_topic: str = ""  # подпись темы на обложке, напр. "Reddit"
    cover_part_template: str = "Часть {n}"
    cover_font: str = ""  # пусто = SUBS_FONT
    cover_seed: str = ""  # пусто = slug проекта

    # Отдельный, более агрессивный стиль для субтитров хука.
    hook_subs_font: str = ""
    hook_subs_font_size: int = 0  # 0 = авто (1.35x от SUBS_FONT_SIZE)
    hook_subs_color: str = "&H0000FFFF"
    hook_subs_highlight_color: str = "&H000000FF"
    hook_subs_outline: int = 6
    hook_subs_shadow: int = 3
    hook_subs_alignment: int = 5  # 5 = центр экрана

    @property
    def resolution(self) -> tuple[int, int]:
        return self.width, self.height


@dataclass
class MediaItem:
    kind: str
    path: Path | None = None
    duration: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class OverlayPlan:
    mode: str = "none"
    ass: Path | None = None
    fonts_dir: Path | None = None
    captions: Path | None = None
    captions_y: int = 1600
    hook: tuple[Path, int] | None = None
    hook_until: float = 0.0
    watermark: tuple[Path, int] | None = None
    cta: tuple[Path, int] | None = None
    cta_from: float = 0.0
    card: tuple[Path, int, int] | None = None
    card_until: float = 0.0
    chat: tuple[Path, int, int] | None = None
    emoji: tuple[Path, int, int] | None = None
