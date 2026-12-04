import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path


# ==== НАСТРОЙКА ====
SAMPLE_RATE = 16000
TRANSCRIPT_VERSION = 2  # v2: абсолютные таймкоды слов (fix relative VAD timestamps)
# ===================

# Параметры Parakeet (заполняются из app.py через .env).
PARAKEET_MODEL = "nemo-parakeet-tdt-0.6b-v3"
PARAKEET_MODEL_DIR = ""
PARAKEET_QUANTIZATION = "int8"
PARAKEET_VAD = "silero"
PARAKEET_USE_VAD = True
PARAKEET_LANGUAGE = ""
PARAKEET_VAD_THRESHOLD = None
PARAKEET_VAD_MIN_SILENCE_MS = None
PARAKEET_VAD_MAX_SPEECH_S = None

_model = None
_model_key = None


def _extract_wav(video_path: str) -> str:
    """Достаёт mono 16kHz PCM WAV из видео во временный файл."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "wav", tmp.name,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tmp.name


# ============================================================
#  Parakeet TDT 0.6B v3 (onnx-asr / ONNX Runtime)
# ============================================================

def _config_key():
    return (
        PARAKEET_MODEL,
        PARAKEET_MODEL_DIR,
        PARAKEET_QUANTIZATION,
        PARAKEET_VAD,
        PARAKEET_USE_VAD,
        PARAKEET_LANGUAGE,
        PARAKEET_VAD_THRESHOLD,
        PARAKEET_VAD_MIN_SILENCE_MS,
        PARAKEET_VAD_MAX_SPEECH_S,
    )


def _get_model():
    """Лениво загружает Parakeet и кэширует модель в памяти."""
    global _model, _model_key

    key = _config_key()
    if _model is not None and _model_key == key:
        return _model

    try:
        import onnx_asr
    except ImportError as e:
        raise RuntimeError(
            "Parakeet STT requires the 'onnx-asr' package. "
            "Install it with: pip install \"onnx-asr[cpu,hub]\""
        ) from e

    model_path = PARAKEET_MODEL_DIR or None
    quantization = PARAKEET_QUANTIZATION or None

    print(
        f"Loading Parakeet model: {PARAKEET_MODEL} "
        f"(quantization={quantization or 'none'}, path={model_path or 'HF cache'})"
    )
    model = onnx_asr.load_model(
        PARAKEET_MODEL,
        model_path,
        quantization=quantization,
    )

    if PARAKEET_USE_VAD:
        vad = onnx_asr.load_vad(PARAKEET_VAD)
        vad_options = {}
        if PARAKEET_VAD_THRESHOLD is not None:
            vad_options["threshold"] = PARAKEET_VAD_THRESHOLD
        if PARAKEET_VAD_MIN_SILENCE_MS is not None:
            vad_options["min_silence_duration_ms"] = PARAKEET_VAD_MIN_SILENCE_MS
        if PARAKEET_VAD_MAX_SPEECH_S is not None:
            vad_options["max_speech_duration_s"] = PARAKEET_VAD_MAX_SPEECH_S
        print(f"Parakeet VAD: {PARAKEET_VAD} {vad_options or '(defaults)'}")
        model = model.with_vad(vad, **vad_options)

    # ВАЖНО: with_timestamps() должен идти после with_vad(), иначе VAD
    # вернёт обычные SegmentResult без токенов и таймкодов.
    model = model.with_timestamps()

    _model = model
    _model_key = key
    print("Parakeet model loaded")
    return _model


def transcribe(video_path: str) -> dict:
    """Распознаёт видео через Parakeet TDT 0.6B v3.

    Результат приводится к формату пайплайна: сегменты со словами и
    таймкодами, совместимыми с LLM-нарезкой и рендером субтитров.
    """
    model = _get_model()
    wav_path = _extract_wav(video_path)

    try:
        recognize_kwargs = {}
        if PARAKEET_LANGUAGE:
            recognize_kwargs["language"] = PARAKEET_LANGUAGE

        if PARAKEET_USE_VAD:
            raw_segments = list(model.recognize(wav_path, **recognize_kwargs))
        else:
            with wave.open(wav_path, "rb") as wf:
                duration = wf.getnframes() / float(wf.getframerate())
            result = model.recognize(wav_path, **recognize_kwargs)
            raw_segments = [_SingleSegment(0.0, duration, result)]
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass

    segments = []
    for seg in raw_segments:
        text = (getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        words = _parakeet_words(
            getattr(seg, "tokens", None),
            getattr(seg, "timestamps", None),
            float(seg.start),
            float(seg.end),
        )
        if not words:
            # Без таймкодов слов сегмент бесполезен для нарезки/субтитров.
            continue
        segments.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": text,
            "words": words,
        })

    return {
        "source": video_path,
        "language": PARAKEET_LANGUAGE or "auto",
        "language_probability": None,
        "stt_engine": "parakeet",
        "stt_model": PARAKEET_MODEL,
        "transcript_version": TRANSCRIPT_VERSION,
        "segments": segments,
    }


# Совместимость со старым именем.
transcribe_parakeet = transcribe


class _SingleSegment:
    def __init__(self, start, end, result):
        self.start = start
        self.end = end
        self.text = result.text
        self.tokens = result.tokens
        self.timestamps = result.timestamps
        self.logprobs = result.logprobs


def _parakeet_words(tokens, timestamps, seg_start, seg_end) -> list[dict]:
    """Склеивает subword-токены Parakeet в слова с таймкодами.

    В словаре NeMo граница слова кодируется пробелом (▁). Таймкод токена —
    это время его начала. onnx-asr/VAD отдаёт таймкоды относительно начала
    сегмента, поэтому при необходимости добавляем seg_start.
    """
    if not tokens:
        return []

    token_ts = [float(t) for t in timestamps] if timestamps else []
    # onnx-asr для VAD-сегментов возвращает timestamps относительно сегмента.
    offset = 0.0
    if token_ts and seg_start > 0.05 and token_ts[0] < seg_start - 0.05:
        offset = seg_start

    words = []
    current_parts: list[str] = []
    current_start = None
    current_last_ts = None

    def flush():
        nonlocal current_parts, current_start, current_last_ts
        if current_parts and current_start is not None:
            words.append({
                "start": float(current_start),
                "end": float(current_start),  # заполним ниже
                "text": "".join(current_parts),
                "probability": None,
                "_last_ts": current_last_ts,
            })
        current_parts = []
        current_start = None
        current_last_ts = None

    for i, raw in enumerate(tokens):
        piece = (raw or "").replace("\u2581", " ")
        if not piece:
            continue
        ts = (token_ts[i] + offset) if i < len(token_ts) else None
        starts_new_word = piece.startswith(" ") or not current_parts

        if starts_new_word and current_parts:
            flush()

        clean = piece.strip()
        if not clean:
            continue
        if current_start is None:
            current_start = ts if ts is not None else seg_start
        if ts is not None:
            current_last_ts = ts
        current_parts.append(clean)

    flush()

    for i, word in enumerate(words):
        start = max(seg_start, word["start"])
        last_ts = word.pop("_last_ts", None)
        if i + 1 < len(words):
            end = words[i + 1]["start"]
        else:
            end = min(seg_end, max((last_ts or seg_end) + 0.35, start + 0.15))
        # Не даём подписи висеть в паузе и не делаем отрицательную длину.
        end = min(end, start + 1.0, seg_end)
        if end <= start:
            end = min(seg_end, start + 0.08)
        word["start"] = start
        word["end"] = end
    return words


def align_words(transcript: dict) -> dict:
    if not isinstance(transcript, dict):
        raise TypeError("transcript must be a dictionary")
    if "segments" not in transcript:
        raise ValueError("Transcript does not contain segments")

    for segment in transcript["segments"]:
        if not segment.get("words"):
            raise ValueError(
                "Word timestamps are missing. "
                "Cannot align words without timestamps."
            )
        for word in segment["words"]:
            start = float(word["start"])
            end = float(word["end"])
            if start < 0 or end < start:
                raise ValueError(f"Invalid word timestamps: {word['text']}")
            word["start"] = start
            word["end"] = end
        segment["words"].sort(key=lambda w: w["start"])

    return transcript
