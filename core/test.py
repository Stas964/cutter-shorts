"""
Скрипт проверки транскрипции (Vosk).
Путь к видео задаётся переменной VIDEO_PATH ниже.
"""

import json
import time
from pathlib import Path

from STT import transcribe, align_words


# ==== НАСТРОЙКА ====
VIDEO_PATH = r"Мое злонамеренное подчинение вышло мне боком (Подчинился назло #40).mp4"
# ===================


def main():
    video_path = Path(VIDEO_PATH)

    if not video_path.exists():
        print(f"File not found: {video_path}")
        return

    print(f"Video: {video_path}")
    print(f"Size:  {video_path.stat().st_size / 1024 / 1024:.2f} MB")
    print("-" * 60)

    t0 = time.time()
    transcript = transcribe(str(video_path))
    t1 = time.time()

    print(f"Transcription time: {t1 - t0:.2f} sec")
    print(f"Language: {transcript['language']}")
    print(f"Segments: {len(transcript['segments'])}")
    print("-" * 60)

    if not transcript["segments"]:
        print("No segments — проверь, есть ли в видео речь.")
        return

    total_words = 0
    for i, seg in enumerate(transcript["segments"]):
        words = seg.get("words") or []
        total_words += len(words)
        print(f"[{i:03}] {seg['start']:7.2f} -> {seg['end']:7.2f} "
              f"| words={len(words):3} | {seg['text'].strip()!r}")

    print("-" * 60)
    print(f"Total words: {total_words}")

    try:
        transcript = align_words(transcript)
        print("align_words: OK")
    except Exception as e:
        print(f"align_words: FAILED -> {e}")

    out_path = video_path.with_suffix(".transcript.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    print(f"Saved transcript: {out_path}")


if __name__ == "__main__":
    main()
