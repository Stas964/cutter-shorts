import json
from pathlib import Path

from core.STT import align_words  # если запускаешь из корня; иначе from STT
from core.LLM import split_into_clips 


TRANSCRIPT_JSON = r"C:\python\cutter_shorts\core\transcript.json"


def main():
    with open(TRANSCRIPT_JSON, "r", encoding="utf-8") as f:
        transcript = json.load(f)

    transcript = align_words(transcript)
    clips = split_into_clips(transcript)

    print(f"Clips: {len(clips)}")
    for i, c in enumerate(clips):
        print(f"[{i}] {c['start']:.2f} -> {c['end']:.2f} "
              f"({c['duration']:.1f}s) segs={c['start_seg']}..{c['end_seg']}")
        print(f"     reason: {c['reason']}")

    out = Path(TRANSCRIPT_JSON).with_suffix(".clips.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"clips": clips}, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
