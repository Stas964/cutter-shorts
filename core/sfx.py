"""Заглушка для звуковых эффектов. В исходнике строит wav из пар (время, звук).
Здесь — no-op, чтобы render.py импортировался без внешних зависимостей."""

from __future__ import annotations

from pathlib import Path


def track(events: list[tuple[float, str]], total: float, out: Path) -> Path | None:
    return None
