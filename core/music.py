"""Заглушка выбора жанра музыки через LLM. В исходнике спрашивает LLM.
Здесь — просто возвращает None, чтобы pick_music падал на корневую папку."""

from __future__ import annotations


def classify_music_mood(llm, script_text: str, subfolders: list[str]) -> str | None:
    return None
