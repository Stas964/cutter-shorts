import json
from pathlib import Path
from core.config import Settings
from core.render import render_clip

TRANSCRIPT_JSON = Path(r"transcript.json")
CLIPS_JSON = Path(r"transcript.clips.json")
VIDEO = Path(r"test_video.mp4")
BG_VIDEO = Path(r"Big Glass bottles on stairs! 🔥😱 #asmr #satisfying.mp4")
OUT_DIR = Path(r"C:\python\cutter_shorts\output")

def main():
    OUT_DIR.mkdir(exist_ok=True)
    transcript = json.loads(TRANSCRIPT_JSON.read_text(encoding="utf-8"))
    clips = json.loads(CLIPS_JSON.read_text(encoding="utf-8"))["clips"]
    settings = Settings(video_encoder="libx264")
    # только первый клип для проверки
    c = clips[0]
    work = OUT_DIR / "work"
    out = OUT_DIR / "clip_00.mp4"
    print(f"Rendering: {c['start']} -> {c['end']} ({c['duration']}s)")
    render_clip(VIDEO, c, transcript, out, work, settings, bg=BG_VIDEO, with_subtitles=True)
    print(f"Done: {out}")

if __name__ == "__main__":
    main()
