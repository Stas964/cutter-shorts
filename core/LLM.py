"""
Разбиение видео на смысловые главы с эффектом Cold Open (хук в начале).
Использует fuzzywuzzy для поиска цитат в тексте.
"""

import json
import math
import os
import re
from fuzzywuzzy import fuzz
from openai import OpenAI

# ==== НАСТРОЙКА ====
LLM_MODEL = os.environ.get("LLM_MODEL", "local-model")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://26.217.1.47:1234/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "lm-studio")

TEMPERATURE = 0.2
REQUEST_TIMEOUT = 600
MAX_TOKENS = 6000

# Сколько серий нужно получить из видео. Единственный параметр нарезки:
# остальные ограничения по длине выводятся из общего времени и этого числа.
# Значение переопределяется в .env: CLIP_COUNT.
TARGET_CLIP_COUNT = 4

# Производные ограничения длины (в секундах ИСХОДНОГО видео, до VOICE_SPEED).
# Пересчитываются в split_into_clips() от длительности транскрипта и CLIP_COUNT.
MAX_CLIP_SEC = 0.0
MIN_CLIP_SEC = 0.0
TARGET_CLIP_MIN_SEC = 0.0
TARGET_CLIP_MAX_SEC = 0.0
MIN_SIMILARITY = 40       # Порог совпадения, ниже которого считаем, что поиск не удался
HOOK_MIN_SCORE = 70       # Минимальное сходство, чтобы хук вообще считался найденным
HOOK_MIN_COVERAGE = 0.5   # Доля слов хука, реально найденных в тексте
# Хук, начинающийся в самом начале клипа, дублирует первые секунды серии.
# Такой хук не нужен: лучше показать серию без него.
HOOK_MIN_OFFSET_SEC = 1.0
CLIP_SPLIT_VERSION = 10   # v10: нарезка по желаемому числу серий, а не по 4 лимитам


def clip_limits(total_sec: float) -> tuple[float, float, float, float]:
    """Ограничения длины серии (min, target_min, target_max, max) в секундах.

    Всё выводится из CLIP_COUNT и длительности истории: пользователь задаёт
    только желаемое число серий. Диапазон вокруг средней длины нужен лишь
    как страховка, чтобы LLM не сделала один огрызок или непомерно длинную часть.
    """
    count = max(1, int(TARGET_CLIP_COUNT))
    avg = max(1.0, float(total_sec) / count)
    return avg * 0.60, avg * 0.80, avg * 1.20, avg * 1.60

# Слова, с которых начинается вопрос (для поиска хука без «?»).
_QUESTION_WORDS = {
    "кто", "что", "почему", "зачем", "как", "когда", "где", "куда",
    "откуда", "чей", "чья", "чьё", "чьи", "какой", "какая", "какое",
    "какие", "каких", "сколько", "неужели", "разве", "ли",
}

# Хвосты роликов и призывы к действию — плохой холодный открывающий кадр.
_BAD_HOOK_MARKERS = (
    "подписывайтесь", "подпишись", "подписывайся", "ставьте лайк",
    "лайк", "комментари", "напишите", "спасибо за просмотр",
    "до встречи", "всем пока", "удачи", "канал", "ролик",
)
# ===================

_SYSTEM_PROMPT = """\
You are a viral TikTok/Shorts editor who turns a long Reddit-style story into a
bingeable series of episodes. Maximize retention and make viewers watch every episode.

RULES:
1. Output ONLY a raw JSON object. No markdown, no comments.
2. Schema:
   {{"clips": [{{"part": "<short label in Russian>", \
"start_seg": <int: transcript [i] number where the episode starts>, \
"end_seg": <int: transcript [i] number where the episode ends>, \
"text_start": "<exact quote from the START of the chapter>", \
"text_end": "<exact quote from the END of the chapter (cliffhanger)>", \
"hook_phrase": "<3-8 words: the strongest short question from the CLIMAX, copied verbatim from the transcript>", \
"hook_seg": <integer: the [i] segment number where hook_phrase is located>, \
"description": "<1-2 sentences>", "tags": "<comma-separated>", "skip": <bool>}}]}}

3. CUT BY SEGMENT NUMBERS, BY MEANING:
   - start_seg and end_seg MUST be existing [i] numbers from the transcript,
     and start_seg <= end_seg.
   - An episode covers every segment from start_seg to end_seg inclusive.
   - Split at natural story beats: a reveal, a betrayal, a confrontation, a twist,
     a decision, a turning point.
   - Each chapter must be one self-contained episode with its own mini-arc.
   - The transcript must become exactly <<CLIP_COUNT>> episodes.
   - Target about <<TARGET_AVG>> seconds of speech per episode. Add up the
     durations shown next to segments; keep episodes close to that length.
   - Never make an episode shorter than ~<<MIN_SEC>> seconds; short fragments are not episodes.
   - Never cut in the middle of a scene, argument or explanation.
   - The END of each episode must be a cliffhanger: a shocking line, a reveal,
     an accusation, a threat or an unanswered question. Make the viewer need the next one.

4. COVERAGE AND ORDER: chapters must follow the story in order, never overlap,
   and together cover the WHOLE transcript. The first chapter starts at the very
   beginning; the last chapter ends at the very end.

5. QUOTES: text_start, text_end and hook_phrase MUST be copied VERBATIM from
   the transcript — character for character, same word forms, same order.
   Never paraphrase, translate, shorten or invent a quote. Before answering,
   verify that each quote appears in the transcript segment you reference.

6. COLD OPEN: For `text_start`, pick the actual beginning of the chapter.
   For `hook_phrase`, find the strongest spoken line in the middle/climax and
   PREFER a short, self-contained question (3-8 words). A good hook question:
   - already exists in the transcript and is copied VERBATIM from ONE segment
     (never stitch words across segments and never invent a question);
   - reads as a real or rhetorical question: it has a question word in the
     transcript's language (for Russian: кто, что, почему, зачем, как, когда,
     где, куда, откуда, чей, какой, сколько, неужели, разве, ли) or the
     transcript marks it with "?";
   - is a complete thought that creates curiosity or shock without context;
   - is not a fragment or a filler phrase (e.g. "а что если", "как же так").
   If the chapter has several questions, choose the most emotional or revealing
   one near the climax. A question is preferred over a statement, even a
   shocking one. Only if the chapter has no natural question, fall back to a
   short, shocking 2-5 word statement copied verbatim from the climax.
   If you cannot find an exact question or statement, set `hook_phrase` to "".
   `hook_seg` MUST be an existing [i] segment number from the transcript,
   inside this chapter, where that exact phrase is spoken.

7. Every quote must be unique.
"""

_client = None

def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=REQUEST_TIMEOUT)
    return _client

def _fmt_ts(sec: float) -> str:
    sec = max(0, int(round(float(sec))))
    return f"{sec // 60}:{sec % 60:02d}"


def _format_segments(segments: list) -> str:
    lines = []
    for i, seg in enumerate(segments):
        text = (seg.get("text") or "").strip().replace("\n", " ")
        try:
            a, b = float(seg["start"]), float(seg["end"])
            stamp = f"{_fmt_ts(a)}-{_fmt_ts(b)} ({max(1, round(b - a))}s) "
        except (KeyError, TypeError, ValueError):
            stamp = ""
        lines.append(f"[{i}] {stamp}{text}")
    return "\n".join(lines)

def _call_llm_text(system_prompt: str, user_prompt: str, *,
                   temperature: float = TEMPERATURE,
                   max_tokens: int = MAX_TOKENS) -> str:
    client = _get_client()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "text"},
    )
    return resp.choices[0].message.content


def split_signature() -> str:
    """Ключ кэша нарезки: версия логики + желаемое число серий."""
    return f"{CLIP_SPLIT_VERSION}:{max(1, int(TARGET_CLIP_COUNT))}"


def _system_prompt() -> str:
    """Подставляет актуальные лимиты длины в системный промпт."""
    count = max(1, int(TARGET_CLIP_COUNT))
    avg = (TARGET_CLIP_MIN_SEC + TARGET_CLIP_MAX_SEC) / 2.0 if count else 0
    return (
        _SYSTEM_PROMPT
        .replace("<<CLIP_COUNT>>", str(count))
        .replace("<<TARGET_AVG>>", str(int(round(avg))))
        .replace("<<MIN_SEC>>", str(int(MIN_CLIP_SEC)))
    )


def _call_llm(user_prompt: str) -> str:
    return _call_llm_text(_system_prompt(), user_prompt)


TITLE_PROMPT_VERSION = 2

_TITLE_SYSTEM_PROMPT = """\
Ты — редактор коротких видео (Shorts/Reels). Придумываешь название серии по истории.
Правила:
- 2–4 слова, не больше 4.
- Только название: без кавычек, точки, эмодзи и пояснений.
- На русском языке.
- Название должно напрямую называть главное событие истории: конкретное действие,
  поступок или поворот, вокруг которого держится сюжет.
- Смысловой центр названия — что произошло, а не общая тема, настроение, мораль
  или метафора. По названию должно быть понятно само событие.
- Не используй абстрактные формулы и оценочные обороты вместо события.
- Не описывай жанр и не повторяй служебные слова рубрики.
- Перед ответом проверь: если название подходит к любой другой истории так же,
  как к этой, — придумай другое, привязанное к конкретному событию.
"""


def _clean_title(raw: str, max_words: int = 4) -> str:
    s = _strip_code_fences(raw or "")
    s = s.splitlines()[0].strip() if s else ""
    s = s.strip("\"'«»“”„` ")
    s = re.sub(r"^(?:название|title)\s*[:\-–—]\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[*_#]+", "", s)
    s = re.sub(r"[^\w\s\-]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip(" -")
    words = s.split()
    if len(words) > max_words:
        words = words[:max_words]
    # Не оставляем в конце служебное слово после обрезки («... меня и»).
    tail_stop = {
        "и", "а", "но", "в", "во", "на", "с", "со", "к", "ко", "о", "об",
        "от", "до", "по", "за", "из", "у", "не", "что", "как", "же", "ли",
        "бы", "это", "то", "для", "при", "над", "под", "без",
    }
    while len(words) > 1 and words[-1].lower() in tail_stop:
        words.pop()
    s = " ".join(words).strip()
    if not s:
        return ""
    return s[0].upper() + s[1:]


def generate_series_title(transcript: dict, clips: list | None = None,
                          max_words: int = 4) -> str:
    """Короткое название серии (до max_words слов) по тексту истории."""
    segments = transcript.get("segments") or []
    if not segments:
        return ""
    text = " ".join((s.get("text") or "").strip() for s in segments)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # Начало задаёт завязку, конец — развязку; середину для названия не берём.
    if len(text) > 5000:
        text = text[:2600] + " ... " + text[-2400:]

    parts = [str(c.get("part") or "").strip() for c in (clips or [])]
    parts = [p for p in parts if p]
    parts_line = f"\n\nГлавы: {'; '.join(parts)}" if parts else ""

    user_prompt = (
        f"История:\n{text}{parts_line}\n\n"
        f"Придумай название серии (до {max_words} слов) и верни только его."
    )
    raw = _call_llm_text(
        _TITLE_SYSTEM_PROMPT, user_prompt, temperature=0.5, max_tokens=60,
    )
    return _clean_title(raw, max_words)

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()

def _normalize(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def _normalize_tags(raw) -> str:
    if raw is None: return ""
    if isinstance(raw, list): parts = [str(t).strip() for t in raw]
    else: parts = [p.strip() for p in str(raw).replace("#", "").split(",")]
    parts = [p.lower() for p in parts if p]
    seen = []
    for p in parts:
        if p not in seen: seen.append(p)
    return ", ".join(seen[:8])

def _build_flat_text(segments: list) -> tuple[str, list[int], list[tuple[float, float]]]:
    """Собирает весь текст в одну строку.

    Возвращает:
      flat_text   — нормализованный текст;
      word_to_seg — индекс сегмента для каждого слова;
      word_times  — (start, end) для каждого слова.

    Таймкоды берутся из word-level данных транскрипта, поэтому по индексу слова можно
    получить точное время, а не только начало сегмента (важно для хука).
    """
    words: list[str] = []
    word_to_seg: list[int] = []
    word_times: list[tuple[float, float]] = []

    for i, seg in enumerate(segments):
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                t = _normalize(w.get("text") or "")
                if not t:
                    continue
                ws, we = float(w["start"]), float(w["end"])
                for token in t.split():
                    words.append(token)
                    word_to_seg.append(i)
                    word_times.append((ws, we))
        else:
            # fallback, если у сегмента нет word-level таймкодов
            t = _normalize(seg.get("text") or "")
            if not t:
                continue
            ws, we = float(seg["start"]), float(seg["end"])
            for token in t.split():
                words.append(token)
                word_to_seg.append(i)
                word_times.append((ws, we))

    return " ".join(words), word_to_seg, word_times


def _first_word_idx(word_to_seg: list[int], seg_idx: int) -> int:
    """Индекс первого слова, относящегося к сегменту seg_idx (или дальше)."""
    for i, s in enumerate(word_to_seg):
        if s >= seg_idx:
            return i
    return len(word_to_seg)


def _between_words(prev_end: float, next_start: float,
                   max_pad: float | None = None) -> float:
    """Точка разреза в паузе между словами.

    По умолчанию — середина паузы. max_pad ограничивает отступ от края слова
    (нужно для хука, чтобы в начало ролика не попала половина длинной паузы).
    Если слова перекрываются по таймкодам (бывает у STT), берём середину
    перекрытия: соседние клипы режутся в одной точке, без разрыва и наложения.
    """
    if next_start > prev_end + 1e-4:
        pad = (next_start - prev_end) / 2.0
        if max_pad is not None:
            pad = min(pad, max_pad)
        return prev_end + pad
    return (prev_end + next_start) / 2.0


def _find_token_span(tokens: list[str],
                     target: list[str]) -> tuple[int, int] | None:
    """Ищет непрерывный фрагмент target в tokens (точное совпадение)."""
    n = len(target)
    if n == 0 or n > len(tokens):
        return None
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == target:
            return i, i + n - 1
    # Редкий случай: STT-текст сегмента чуть отличается от word-таймкодов.
    best = None
    best_score = 0.0
    target_s = " ".join(target)
    for i in range(len(tokens) - n + 1):
        score = fuzz.ratio(target_s, " ".join(tokens[i:i + n]))
        if score > best_score:
            best_score = score
            best = (i, i + n - 1)
    return best if best_score >= 85 else None


def _sentence_spans(seg: dict) -> list[dict]:
    """Разбивает сегмент на предложения и привязывает их к словам."""
    text = str(seg.get("text") or "").strip()
    words = seg.get("words") or []
    if not text or not words:
        return []

    indexed = []
    for i, w in enumerate(words):
        # Одно слово STT может после нормализации дать два токена («из-за»).
        for token in _normalize(w.get("text") or "").split():
            indexed.append((i, token))
    flat = [t for _, t in indexed]
    if not flat:
        return []

    out = []
    for sent in re.split(r"(?<=[.!?…])\s+", text):
        sent = sent.strip()
        if not sent:
            continue
        tokens = _normalize(sent).split()
        if not tokens:
            continue
        pos = _find_token_span(flat, tokens)
        if pos is None:
            continue
        a, b = pos
        # «?» — самый надёжный признак. Без него вопросом считаем только
        # короткую фразу с вопросительным словом в начале и без запятой:
        # «Когда мне была нужна поддержка, ...» — это придаточное, не вопрос.
        is_question = (
            "?" in sent
            or (
                tokens[0] in _QUESTION_WORDS
                and len(tokens) <= 10
                and "," not in sent
            )
        )
        out.append({
            "text": sent,
            "tokens": tokens,
            "a": indexed[a][0],
            "b": indexed[b][0],
            "question": is_question,
        })
    return out


def _is_bad_hook_text(text: str) -> bool:
    norm = _normalize(text)
    return any(marker in norm for marker in _BAD_HOOK_MARKERS)


def _phrase_sentence(segments: list, start_idx: int, end_idx: int,
                     phrase: str) -> tuple[dict, dict] | None:
    """Находит предложение, внутри которого лежит цитата.

    Сначала точное совпадение. Если модель чуть исказила словоформу или
    цитата перешла границу сегмента, берём предложение с максимальным
    пересечением слов (но не меньше 60% слов цитаты).
    """
    target = _normalize(phrase).split()
    n = len(target)
    if not n:
        return None
    start_idx = max(0, start_idx)
    end_idx = min(len(segments) - 1, end_idx)
    target_set = set(target)
    best = None
    best_overlap = 0.0
    for si in range(start_idx, end_idx + 1):
        seg = segments[si]
        for sp in _sentence_spans(seg):
            tokens = sp["tokens"]
            for i in range(len(tokens) - n + 1):
                if tokens[i:i + n] == target:
                    return seg, sp
            overlap = len(target_set & set(tokens)) / len(target_set)
            if overlap > best_overlap:
                best_overlap = overlap
                best = (seg, sp)
    if best is not None and best_overlap >= 0.6:
        return best
    return None


def _span_hook(seg: dict, a: int, b: int) -> tuple[float, float, str] | None:
    words = seg.get("words") or []
    if a < 0 or b >= len(words) or b < a:
        return None
    h_start = float(words[a]["start"])
    h_end = float(words[b]["end"])
    text = " ".join(str(words[i].get("text", "")).strip() for i in range(a, b + 1))
    return h_start, h_end, text


def _best_question_hook(segments: list, start_idx: int, end_idx: int,
                        prefer_idx: int | None = None
                        ) -> tuple[float, float, str] | None:
    """Ищет лучший настоящий вопрос внутри клипа.

    Нужен, когда LLM перефразировала вопрос и дословный поиск не сработал.
    В отличие от старого фолбэка не берёт случайные слова с начала сегмента.
    """
    if not segments:
        return None
    start_idx = max(0, start_idx)
    end_idx = min(len(segments) - 1, end_idx)
    if end_idx < start_idx:
        return None

    best = None
    best_score = -1.0
    span_total = max(1, end_idx - start_idx)
    for si in range(start_idx, end_idx + 1):
        for sp in _sentence_spans(segments[si]):
            if not sp["question"]:
                continue
            tokens = sp["tokens"]
            n = len(tokens)
            if n < 2 or n > 14:
                continue
            if all(t in _QUESTION_WORDS for t in tokens):
                continue
            if _is_bad_hook_text(sp["text"]):
                continue

            score = 0.0
            if "?" in sp["text"]:
                score += 5.0
            if tokens[0] in _QUESTION_WORDS:
                score += 2.0
            if 3 <= n <= 9:
                score += 3.0
            elif n <= 12:
                score += 1.0
            else:
                score -= 1.0
            if prefer_idx is not None and si == prefer_idx:
                score += 3.0
            # Ближе к концу клипа — ближе к кульминации.
            score += 2.0 * (si - start_idx) / span_total

            if score > best_score:
                best_score = score
                best = (segments[si], sp)

    if best is None:
        return None
    seg, sp = best
    return _span_hook(seg, sp["a"], sp["b"])


def _last_sentence_hook(segments: list, start_idx: int, end_idx: int
                        ) -> tuple[float, float, str] | None:
    """Последнее нормальное предложение клипа как клиффхэнгер.

    Лучше полная фраза «Ты наказан, иди в свою комнату...», чем случайные
    последние три слова вроде «звонить отцу».
    """
    if not segments:
        return None
    start_idx = max(0, start_idx)
    end_idx = min(len(segments) - 1, end_idx)
    for si in range(end_idx, start_idx - 1, -1):
        seg = segments[si]
        for sp in reversed(_sentence_spans(seg)):
            n = len(sp["tokens"])
            if 3 <= n <= 12 and not _is_bad_hook_text(sp["text"]):
                return _span_hook(seg, sp["a"], sp["b"])
    return None


def _nearest_time(values: list[float], target: float,
                  tolerance: float = 0.05) -> int | None:
    """Индекс ближайшего таймкода в пределах tolerance (или None)."""
    best_i = None
    best_d = tolerance
    for i, v in enumerate(values):
        d = abs(float(v) - target)
        if d <= best_d:
            best_i, best_d = i, d
    return best_i


def _snap_clip_edges(clip: dict, word_to_seg: list[int],
                     word_times: list[tuple[float, float]]) -> None:
    """Сдвигает начало/конец клипа в паузу между словами.

    Границы клипа заданы сегментами, а сегменты могут начинаться/заканчиваться
    ровно на краю слова. Из-за этого первый/последний слог иногда «съедался».
    Берём середину паузы: перед первым словом клипа и после последнего.
    """
    if not word_times:
        return
    a = int(clip["start_seg"])
    b = int(clip["end_seg"])
    first = _first_word_idx(word_to_seg, a)
    last = _first_word_idx(word_to_seg, b + 1) - 1
    if first >= len(word_times) or last < first:
        return

    old_start = float(clip["start"])
    old_end = float(clip["end"])
    new_start = old_start
    new_end = old_end

    if first > 0:
        prev_end = float(word_times[first - 1][1])
        cur_start = float(word_times[first][0])
        new_start = max(0.0, _between_words(prev_end, cur_start))

    if last + 1 < len(word_times):
        cur_end = float(word_times[last][1])
        nxt_start = float(word_times[last + 1][0])
        new_end = _between_words(cur_end, nxt_start)

    if new_end - new_start <= 0.05:
        return

    clip["start"] = round(new_start, 3)
    clip["end"] = round(new_end, 3)
    clip["duration"] = round(new_end - new_start, 2)

    # Хук задан абсолютным временем — пересчитываем смещение от нового начала.
    ht = clip.get("hook_time")
    if ht is not None:
        clip["hook_time_rel"] = round(max(0.0, float(ht) - new_start), 3)
    elif clip.get("hook_time_rel") is not None:
        rel = float(clip["hook_time_rel"]) + (old_start - new_start)
        clip["hook_time_rel"] = round(max(0.0, rel), 3)
    dbg = clip.get("_debug")
    if isinstance(dbg, dict) and clip.get("hook_time_rel") is not None:
        dbg["hook_time_rel"] = clip["hook_time_rel"]


def _snap_hook_edges(clip: dict,
                     word_times: list[tuple[float, float]]) -> None:
    """Сдвигает границы хука в паузы между словами, не обрезая слоги."""
    ht = clip.get("hook_time")
    dur = float(clip.get("hook_dur") or 0.0)
    if ht is None or dur <= 0 or not word_times:
        return

    h_start = float(ht)
    h_end = h_start + dur
    starts = [float(w[0]) for w in word_times]
    ends = [float(w[1]) for w in word_times]

    # Небольшой отступ от края слова защищает от обрезанных слогов, но не
    # добавляет полсекунды тишины в начало/конец хука.
    i = _nearest_time(starts, h_start)
    if i is not None:
        if i > 0:
            prev_end = float(word_times[i - 1][1])
            cur_start = float(word_times[i][0])
            h_start = _between_words(prev_end, cur_start, max_pad=0.08)
        else:
            h_start = float(word_times[i][0])
        h_start = max(float(clip["start"]), h_start)

    j = _nearest_time(ends, h_end)
    if j is not None:
        if j + 1 < len(word_times):
            cur_end = float(word_times[j][1])
            nxt_start = float(word_times[j + 1][0])
            h_end = _between_words(cur_end, nxt_start, max_pad=0.12)
        else:
            h_end = float(word_times[j][1])
        h_end = min(float(clip["end"]), h_end)

    if h_end - h_start <= 0.05:
        return

    clip["hook_time"] = round(h_start, 3)
    clip["hook_dur"] = round(h_end - h_start, 3)
    clip["hook_time_rel"] = round(max(0.0, h_start - float(clip["start"])), 3)
    dbg = clip.setdefault("_debug", {})
    dbg["hook_time"] = clip["hook_time"]
    dbg["hook_time_rel"] = clip["hook_time_rel"]
    dbg["hook_dur"] = clip["hook_dur"]


def _clip_end_hook(start_time: float, end_time: float, flat_text: str,
                   word_times: list[tuple[float, float]], n: int = 3) -> tuple[float, float, str] | None:
    """Последний фолбэк: последние n слов клипа (клиффхэнгер).

    Гарантирует, что у каждого клипа будет хук из реально произнесённых слов,
    даже если модель ошиблась с цитатой и номером сегмента.
    """
    if not word_times:
        return None

    words = flat_text.split()
    idxs = [
        i for i, (ws, we) in enumerate(word_times)
        if ws >= start_time - 1e-6 and we <= end_time + 1e-6 and i < len(words)
    ]
    if not idxs:
        return None

    chosen = idxs[-max(1, n):]
    h_start = float(word_times[chosen[0]][0])
    h_end = float(word_times[chosen[-1]][1])
    text = " ".join(words[i] for i in chosen)
    return h_start, h_end, text


def _as_seg_index(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _segment_gap(segments: list, i: int) -> float:
    if i + 1 >= len(segments):
        return 0.0
    try:
        return max(0.0, float(segments[i + 1]["start"]) - float(segments[i]["end"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def _pick_split_end(segments: list, start_idx: int, hard_end_idx: int,
                    max_sec: float) -> int:
    """Последний сегмент, укладывающийся в max_sec, с предпочтением паузы.

    Авто-нарезка — только страховка, если модель всё же вернула слишком длинную
    главу. Режем по границе сегмента и стараемся попасть в естественную паузу
    или конец фразы ближе к лимиту, а не рубить посреди мысли.
    """
    start_time = float(segments[start_idx]["start"])
    last_ok = start_idx
    for j in range(start_idx, hard_end_idx + 1):
        if float(segments[j]["end"]) - start_time <= max_sec:
            last_ok = j
        else:
            break

    # Ищем лучшую паузу в последней четверти допустимого куска, но не
    # раньше MIN_CLIP_SEC — иначе «естественная пауза» делает огрызок на 20-40с.
    span = last_ok - start_idx
    min_sec = min(MIN_CLIP_SEC, max_sec)
    min_j = start_idx
    for j in range(start_idx, last_ok + 1):
        if float(segments[j]["end"]) - start_time >= min_sec:
            min_j = j
            break

    window_start = max(start_idx, last_ok - max(2, span // 4), min_j)
    best_idx = last_ok
    best_score = -1.0
    for j in range(window_start, last_ok + 1):
        text = (segments[j].get("text") or "").strip()
        score = _segment_gap(segments, j)
        if text.endswith((".", "!", "?", "…", ":")):
            score += 1.0
        if score > best_score:
            best_score = score
            best_idx = j
    return best_idx


def _apply_part_hook(clip: dict, segments: list, flat_text: str,
                     word_times: list[tuple[float, float]]) -> None:
    """Хук для авто-нарезанной части: последняя осмысленная фраза."""
    fb = _last_sentence_hook(
        segments, int(clip["start_seg"]), int(clip["end_seg"]),
    )
    if not fb:
        fb = _clip_end_hook(clip["start"], clip["end"], flat_text, word_times, n=3)
    dbg = clip.setdefault("_debug", {})
    if not fb:
        clip["hook_time"] = None
        clip["hook_time_rel"] = None
        clip["hook_dur"] = 0.0
        dbg.update({"hook_source": None, "hook_text": ""})
        return

    h_start, h_end, text = fb
    clip["hook_time"] = h_start
    clip["hook_time_rel"] = h_start - clip["start"]
    clip["hook_dur"] = h_end - h_start
    dbg.update({
        "hook_source": "split_end",
        "hook_text": text,
        "sim_hook": 0.0,
        "hook_time": h_start,
        "hook_time_rel": clip["hook_time_rel"],
        "hook_dur": clip["hook_dur"],
    })


def _recompute_clip_times(clip: dict, segments: list) -> None:
    a = int(clip["start_seg"])
    b = int(clip["end_seg"])
    clip["start"] = float(segments[a]["start"])
    clip["end"] = float(segments[b]["end"])
    clip["duration"] = round(clip["end"] - clip["start"], 2)


def _ensure_hook(clip: dict, segments: list, flat_text: str,
                 word_times: list[tuple[float, float]]) -> None:
    """Оставляет хук, если он всё ещё внутри клипа, иначе собирает новый."""
    h = clip.get("hook_time")
    dur = float(clip.get("hook_dur") or 0.0)
    if h is not None and dur > 0 and clip["start"] - 0.05 <= float(h) <= clip["end"] + 0.05:
        clip["hook_time_rel"] = max(0.0, float(h) - clip["start"])
        dbg = clip.setdefault("_debug", {})
        dbg["hook_time"] = float(h)
        dbg["hook_time_rel"] = clip["hook_time_rel"]
        return
    _apply_part_hook(clip, segments, flat_text, word_times)


def _drop_leading_hook(clip: dict) -> None:
    """Убирает хук, который начинается почти в самом начале клипа.

    Тизер нужен, чтобы заинтриговать фрагментом из середины/кульминации.
    Если он совпадает с началом серии, зритель просто дважды слышит одно и
    то же — такой хук только портит впечатление, поэтому его не используем.
    """
    rel = clip.get("hook_time_rel")
    if rel is None:
        return
    try:
        rel = float(rel)
    except (TypeError, ValueError):
        return
    if rel >= HOOK_MIN_OFFSET_SEC:
        return

    clip["hook_time"] = None
    clip["hook_time_rel"] = None
    clip["hook_dur"] = 0.0
    dbg = clip.setdefault("_debug", {})
    dbg.update({
        "hook_source": None,
        "hook_text": "",
        "hook_dropped": "clip_start",
    })


def _normalize_coverage(clips: list, segments: list) -> list:
    """Делает главы непрерывными: без дыр и перекрытий, от начала до конца.

    LLM иногда ошибается с цитатой начала главы, и поиск находит её на 40-100
    секунд позже. В результате кусок истории выпадал. Здесь каждая следующая
    глава начинается сразу после предыдущей, а последняя доходит до конца.
    """
    if not clips:
        return clips

    clips[0]["start_seg"] = 0
    _recompute_clip_times(clips[0], segments)

    for i in range(1, len(clips)):
        prev = clips[i - 1]
        cur = clips[i]
        cur["start_seg"] = int(prev["end_seg"]) + 1
        if int(cur["end_seg"]) < int(cur["start_seg"]):
            cur["end_seg"] = cur["start_seg"]
        _recompute_clip_times(cur, segments)

    last = clips[-1]
    last["end_seg"] = len(segments) - 1
    if int(last["start_seg"]) > int(last["end_seg"]):
        last["start_seg"] = int(last["end_seg"])
    _recompute_clip_times(last, segments)
    return clips


def _merge_short_clips(clips: list, segments: list, flat_text: str,
                       word_times: list[tuple[float, float]]) -> list:
    """Склеивает эпизоды короче MIN_CLIP_SEC с соседями.

    Склейка идёт только целыми главами и только вперёд. Число клипов при
    этом строго уменьшается, поэтому нет бесконечного перекидывания
    сегментов между двумя короткими соседями.
    """
    if len(clips) <= 1:
        for c in clips:
            _ensure_hook(c, segments, flat_text, word_times)
        return clips

    merged: list = []
    cur = None
    for c in clips:
        if cur is None:
            cur = c
            continue
        if float(cur.get("duration") or 0.0) < MIN_CLIP_SEC - 0.5:
            # Короткая глава забирает следующую целиком.
            cur["end_seg"] = c["end_seg"]
            _recompute_clip_times(cur, segments)
        else:
            merged.append(cur)
            cur = c

    if cur is not None:
        merged.append(cur)

    # Последняя глава не смогла дотянуть вперёд — присоединяем её к предыдущей.
    if len(merged) > 1 and \
            float(merged[-1].get("duration") or 0.0) < MIN_CLIP_SEC - 0.5:
        last = merged.pop()
        merged[-1]["end_seg"] = last["end_seg"]
        _recompute_clip_times(merged[-1], segments)

    for c in merged:
        _ensure_hook(c, segments, flat_text, word_times)
    return merged


def _choose_split_parts(remaining: float, target: float,
                        min_sec: float, max_sec: float) -> int | None:
    """Число частей, при котором каждая часть близка к target.

    Возвращает None, если разбить главу так, чтобы все части попали в
    диапазон [min_sec, max_sec], невозможно. Тогда лучше оставить одну
    длинную серию, чем создать несколько огрызков.
    """
    if remaining <= 0 or min_sec <= 0 or max_sec < min_sec or target <= 0:
        return None
    lo = max(2, math.ceil(remaining / max_sec))
    hi = int(remaining // min_sec)
    if hi < lo:
        return None
    want = max(2, round(remaining / target))
    return min(max(want, lo), hi)


def _split_long_clips(clips: list, segments: list, flat_text: str,
                      word_times: list[tuple[float, float]]) -> list:
    """Делит главы длиннее MAX_CLIP_SEC на несколько серий.

    Это страховка поверх смысловой нарезки LLM: даже если модель вернула одну
    очень длинную главу, зритель получит несколько эпизодов по ≤ MAX_CLIP_SEC,
    а содержание не потеряется. Каждая дополнительная часть получает свой хук —
    последние слова этой части (клиффхэнгер).
    """
    out: list = []
    for clip in clips:
        end_idx = int(clip.get("end_seg", 0))
        start_idx = int(clip.get("start_seg", 0))
        duration = float(clip.get("duration") or 0.0)
        if duration <= MAX_CLIP_SEC + 0.5 or end_idx <= start_idx:
            out.append(clip)
            continue

        bounds: list[tuple[int, int]] = []
        cur = start_idx
        while cur <= end_idx:
            remaining = float(segments[end_idx]["end"]) - float(segments[cur]["start"])
            if remaining <= MAX_CLIP_SEC:
                cut = end_idx
            else:
                # Делим на части по целевому диапазону, а не по максимуму:
                # иначе серии выходят ближе к MAX_CLIP_SEC, чем к цели.
                target_sec = (TARGET_CLIP_MIN_SEC + TARGET_CLIP_MAX_SEC) / 2.0
                parts = _choose_split_parts(
                    remaining, target_sec, MIN_CLIP_SEC, MAX_CLIP_SEC,
                )
                if parts is None:
                    # Валидного разбиения нет — не плодим огрызки.
                    cut = end_idx
                else:
                    aim = remaining / parts
                    cut = _pick_split_end(
                        segments, cur, end_idx, min(MAX_CLIP_SEC, aim),
                    )
            if cut < cur:
                cut = cur
            bounds.append((cur, cut))
            if cut >= end_idx:
                break
            cur = cut + 1

        for n, (a, b) in enumerate(bounds, 1):
            part = dict(clip)
            part["_debug"] = dict(clip.get("_debug") or {})
            part["start_seg"], part["end_seg"] = a, b
            part["start"] = float(segments[a]["start"])
            part["end"] = float(segments[b]["end"])
            part["duration"] = round(part["end"] - part["start"], 2)
            if len(bounds) > 1:
                base = (clip.get("part") or "Эпизод").strip()
                part["part"] = f"{base} · ч.{n}"

            keep_hook = (
                n == 1
                and clip.get("hook_time") is not None
                and clip.get("hook_dur", 0) > 0
                and part["start"] <= float(clip["hook_time"])
                and float(clip["hook_time"]) + float(clip["hook_dur"]) <= part["end"] + 0.05
            )
            if keep_hook:
                part["hook_time_rel"] = float(clip["hook_time"]) - part["start"]
                part["_debug"].update({
                    "hook_time": part["hook_time"],
                    "hook_time_rel": part["hook_time_rel"],
                })
            else:
                _apply_part_hook(part, segments, flat_text, word_times)

            out.append(part)

    return out


def _hook_from_segment(seg: dict, q_hook: str, window: int) -> tuple[float, float, str] | None:
    """Фолбэк по сегменту-кульминации.

    Сюда попадаем только если дословный поиск цитаты не удался. Сначала
    ищем в сегменте настоящий вопрос: он всегда лучше случайного обрывка.
    Если вопросов нет — пробуем окно, реально пересекающееся с `hook_phrase`.
    """
    words = seg.get("words") or []
    if not words:
        return None

    # Настоящий вопрос из сегмента-кульминации.
    q_fb = _best_question_hook([seg], 0, 0, prefer_idx=0)
    if q_fb is not None:
        return q_fb

    tokens = [_normalize(w.get("text") or "") for w in words]
    q_norm = _normalize(q_hook)
    q_words = q_norm.split()
    n = max(2, min(8, window or len(q_words) or 3))
    n = min(n, len(words))
    if not q_words:
        return None

    best_score = -1.0
    best_start = 0
    best_overlap = 0
    best_ratio = 0.0
    for start in range(0, len(words) - n + 1):
        chunk_tokens = tokens[start:start + n]
        chunk = " ".join(t for t in chunk_tokens if t)
        overlap = len(set(q_words) & set(chunk_tokens))
        ratio = fuzz.partial_ratio(q_norm, chunk)
        score = overlap * 100 + ratio
        if score > best_score:
            best_score = score
            best_start = start
            best_overlap = overlap
            best_ratio = ratio

    # Строже, чем раньше: половина слов цитаты — ещё не цитата.
    need = max(1, math.ceil(len(q_words) * 0.6))
    if best_overlap >= need and best_ratio >= 80.0:
        chosen = words[best_start:best_start + n]
        h_start = float(chosen[0]["start"])
        h_end = float(chosen[-1]["end"])
        text = " ".join(str(w.get("text", "")).strip() for w in chosen)
        return h_start, h_end, text
    return None


def find_segment_id(segments: list, quote: str, start_hint: int = 0,
                    flat_text: str = None, word_to_seg: list[int] = None,
                    word_times: list[tuple[float, float]] | None = None,
                    max_words: int = 300,
                    word_lo: int | None = None,
                    word_hi: int | None = None,
                    scorer=None,
                    break_score: float = 95.0) -> tuple[int, float, int]:
    """
    Ищет цитату в тексте методом скользящего окна.

    По умолчанию использует fuzzywuzzy.partial_ratio (устойчив к перестановке
    слов и опечаткам STT). Для хука передаётся fuzz.ratio + break_score=100,
    чтобы не принять частичное совпадение за точную фразу.

    Возвращает (индекс_сегмента, score, индекс_первого_слова_окна).
    word_lo / word_hi позволяют ограничить поиск конкретным диапазоном слов
    (для хука — строго внутри клипа).
    """
    if scorer is None:
        scorer = fuzz.partial_ratio

    if not quote:
        return start_hint, 0.0, 0

    q_norm = _normalize(quote)
    if not q_norm:
        return start_hint, 0.0, 0

    if flat_text is None or word_to_seg is None:
        flat_text, word_to_seg, word_times = _build_flat_text(segments)

    q_words = q_norm.split()
    window = len(q_words)

    if window < 1:
        return start_hint, 0.0, 0

    flat_words = flat_text.split()

    # Начинаем поиск с сегмента start_hint (если не задан явный диапазон)
    if word_lo is None:
        search_start = 0
        for i, s_idx in enumerate(word_to_seg):
            if s_idx >= start_hint:
                search_start = i
                break
    else:
        search_start = max(0, word_lo)

    if word_hi is not None:
        search_end = min(len(flat_words), word_hi)
    else:
        # Ограничиваем поиск 300 словами вперед, чтобы не тормозило
        search_end = min(len(flat_words), search_start + max_words)

    if search_end - search_start < window:
        return start_hint, 0.0, search_start

    best_score = 0.0
    best_word_idx = search_start

    # Проходимся окном
    for i in range(search_start, search_end - window + 1):
        chunk = " ".join(flat_words[i:i + window])
        score = scorer(q_norm, chunk)

        if score > best_score:
            best_score = score
            best_word_idx = i

            if score >= break_score:
                break

    best_seg_idx = word_to_seg[best_word_idx] if word_to_seg else start_hint
    return best_seg_idx, float(best_score), best_word_idx


def split_into_clips(transcript: dict) -> list:
    # Ограничения длины выводятся из длительности истории и CLIP_COUNT.
    # Ниже ими пользуются все вспомогательные функции нарезки.
    global MIN_CLIP_SEC, TARGET_CLIP_MIN_SEC, TARGET_CLIP_MAX_SEC, MAX_CLIP_SEC

    segments = transcript.get("segments") or []
    if not segments:
        raise ValueError("Transcript has no segments")

    flat_text, word_to_seg, word_times = _build_flat_text(segments)

    total_sec = float(segments[-1]["end"]) - float(segments[0]["start"])
    MIN_CLIP_SEC, TARGET_CLIP_MIN_SEC, TARGET_CLIP_MAX_SEC, MAX_CLIP_SEC = \
        clip_limits(total_sec)

    count = max(1, int(TARGET_CLIP_COUNT))
    avg_sec = total_sec / count

    user_prompt = (
        f"Transcript duration: {_fmt_ts(total_sec)}.\n"
        f"Target: exactly {count} episodes, about {int(round(avg_sec))} seconds each."
        f" (Never shorter than ~{int(MIN_CLIP_SEC)} seconds.)\n\n"
        f"Here is the transcript with segment numbers and timecodes:\n"
        f"{_format_segments(segments)}\n\n"
        f"Cut this story into a bingeable series using the Cold Open technique. "
        f"Each episode must end on a cliffhanger and make the viewer want the next one. "
        f"Cover the whole story from the first segment to the last."
    )

    raw = _call_llm(user_prompt)
    data = json.loads(_strip_code_fences(raw))
    raw_clips = data.get("clips") or []

    clips = []
    current_seg = 0
    
    for i, c in enumerate(raw_clips):
        q_start = c.get("text_start", "")
        q_end = c.get("text_end", "")
        q_hook = c.get("hook_phrase", "")
        
        # 1. Ищем начало. Приоритет — точный номер сегмента от модели,
        #    цитата используется только как резерв для старых ответов.
        raw_start = _as_seg_index(c.get("start_seg"))
        if raw_start is not None and 0 <= raw_start < len(segments):
            start_idx, sim_start = raw_start, 100.0
        else:
            start_idx, sim_start, _ = find_segment_id(
                segments, q_start, current_seg, flat_text, word_to_seg, word_times,
            )

        if start_idx >= len(segments):
            break

        # 2. Ищем конец — тоже сначала по номеру сегмента.
        raw_end = _as_seg_index(c.get("end_seg"))
        if raw_end is not None and start_idx < raw_end < len(segments):
            end_idx, sim_end = raw_end, 100.0
        else:
            end_idx, sim_end, _ = find_segment_id(
                segments, q_end, start_idx + 1, flat_text, word_to_seg, word_times,
            )

        if sim_end < MIN_SIMILARITY or end_idx <= start_idx:
            end_idx = min(len(segments) - 1, start_idx + 6)

        if end_idx <= start_idx:
            end_idx = min(len(segments) - 1, start_idx + 1)
            
        # 3. Жесткая защита от длинных клипов
        start_time = float(segments[start_idx]["start"])
        end_time = float(segments[end_idx]["end"])
        current_dur = end_time - start_time
        
        if current_dur > MAX_CLIP_SEC:
            for j in range(start_idx + 1, end_idx + 1):
                d = float(segments[j]["end"]) - start_time
                if d > MAX_CLIP_SEC:
                    end_idx = j - 1
                    break
            end_time = float(segments[end_idx]["end"])
            current_dur = end_time - start_time
            
            if current_dur > MAX_CLIP_SEC * 1.1:
                end_idx = min(len(segments) - 1, start_idx + 3)
                end_time = float(segments[end_idx]["end"])
                current_dur = end_time - start_time
        
        # Последний клип по существующей логике всё равно растягивается до конца
        # видео (см. пост-обработку ниже). Делаем это заранее, чтобы при выборе
        # хука были видны сегменты из конца главы и hook_seg не оказывался
        # «за границей клипа».
        if i == len(raw_clips) - 1 and end_idx < len(segments) - 1:
            end_idx = len(segments) - 1
            end_time = float(segments[end_idx]["end"])
            current_dur = end_time - start_time

        # 4. Ищем хук строго внутри клипа и берём точные границы по словам.
        #    Раньше старт хука брался как начало сегмента, поэтому в хук мог
        #    попасть не тот фрагмент (или вообще начало главы). Теперь старт и
        #    конец — это реальные word-level таймкоды найденной фразы.
        hook_time = None
        hook_time_rel = None
        hook_dur = 0.0
        hook_word_i = -1
        hook_text = ""
        hook_source = None
        sim_hook = 0.0
        hook_window = len(_normalize(q_hook).split()) if q_hook else 0
        hook_seg_hint = _as_seg_index(c.get("hook_seg"))

        if hook_window >= 1 and word_times:
            hook_lo = _first_word_idx(word_to_seg, start_idx)
            hook_hi = _first_word_idx(word_to_seg, end_idx + 1)

            # Для хука используем строгий fuzz.ratio (не partial_ratio):
            # иначе короткое частичное совпадение принимается за фразу.
            hook_seg_idx, sim_hook, hook_word_i = find_segment_id(
                segments, q_hook, start_idx, flat_text, word_to_seg, word_times,
                word_lo=hook_lo, word_hi=hook_hi,
                scorer=fuzz.ratio, break_score=100.0,
            )

            found_words = flat_text.split()[hook_word_i:hook_word_i + hook_window]
            q_words = _normalize(q_hook).split()
            coverage = (
                len(set(q_words) & set(found_words)) / len(set(q_words))
                if q_words else 0.0
            )

            if (sim_hook >= HOOK_MIN_SCORE and coverage >= HOOK_MIN_COVERAGE
                    and hook_word_i < len(word_times)
                    and start_idx <= word_to_seg[hook_word_i] <= end_idx):
                last_i = min(hook_word_i + hook_window - 1, len(word_times) - 1)
                h_start = max(float(word_times[hook_word_i][0]), start_time)
                h_end = min(float(word_times[last_i][1]), end_time)

                if h_end > h_start:
                    exact_text = " ".join(
                        flat_text.split()[hook_word_i:hook_word_i + hook_window]
                    )
                    # Модель может вернуть обрывок фразы («зачем он тот папа»).
                    # Если он лежит внутри нормального предложения — расширяем
                    # хук до этого предложения, чтобы он звучал как мысль.
                    expanded = _phrase_sentence(
                        segments, start_idx, end_idx, exact_text,
                    )
                    if expanded is not None:
                        seg_e, sp_e = expanded
                        n_e = len(sp_e["tokens"])
                        if 2 <= n_e <= 14 and not _is_bad_hook_text(sp_e["text"]):
                            span = _span_hook(seg_e, sp_e["a"], sp_e["b"])
                            if span:
                                h_start = max(span[0], start_time)
                                h_end = min(span[1], end_time)
                                exact_text = span[2]

                    if h_end > h_start and not _is_bad_hook_text(exact_text):
                        hook_time = h_start
                        hook_time_rel = h_start - start_time
                        hook_dur = h_end - h_start
                        hook_text = exact_text
                        hook_source = "exact"

            # Фолбэк: модель указала сегмент-кульминацию, но цитата не совпала
            # дословно. Берём реальные слова прямо из этого сегмента.
            if hook_time is None and hook_seg_hint is not None \
                    and start_idx <= hook_seg_hint <= end_idx:
                fb = _hook_from_segment(segments[hook_seg_hint], q_hook, hook_window)
                if fb:
                    h_start, h_end, hook_text = fb
                    h_start = max(h_start, start_time)
                    h_end = min(h_end, end_time)
                    if h_end > h_start:
                        hook_time = h_start
                        hook_time_rel = h_start - start_time
                        hook_dur = h_end - h_start
                        hook_source = "segment"
                        sim_hook = 0.0

        # Если LLM перефразировала вопрос, ищем настоящий вопрос в клипе.
        # Это лучше, чем случайные слова из hook_seg.
        if hook_time is None:
            fb = _best_question_hook(
                segments, start_idx, end_idx, prefer_idx=hook_seg_hint,
            )
            if fb:
                h_start, h_end, hook_text = fb
                h_start = max(h_start, start_time)
                h_end = min(h_end, end_time)
                if h_end > h_start:
                    hook_time = h_start
                    hook_time_rel = h_start - start_time
                    hook_dur = h_end - h_start
                    hook_source = "question"
                    sim_hook = 0.0

        # Нет вопросов — берём последнее нормальное предложение клипа.
        if hook_time is None:
            fb = _last_sentence_hook(segments, start_idx, end_idx)
            if fb:
                h_start, h_end, hook_text = fb
                h_start = max(h_start, start_time)
                h_end = min(h_end, end_time)
                if h_end > h_start:
                    hook_time = h_start
                    hook_time_rel = h_start - start_time
                    hook_dur = h_end - h_start
                    hook_source = "sentence"
                    sim_hook = 0.0

        # Последний фолбэк: последние 2-3 реальных слова клипа.
        if hook_time is None and word_times and flat_text:
            fb = _clip_end_hook(start_time, end_time, flat_text, word_times, n=3)
            if fb:
                h_start, h_end, hook_text = fb
                h_start = max(h_start, start_time)
                h_end = min(h_end, end_time)
                if h_end > h_start:
                    hook_time = h_start
                    hook_time_rel = h_start - start_time
                    hook_dur = h_end - h_start
                    hook_source = "clip_end"
                    sim_hook = 0.0

        clips.append({
            "start": start_time,
            "end": end_time,
            "duration": round(current_dur, 2),
            "start_seg": start_idx,
            "end_seg": end_idx,
            "skip": bool(c.get("skip", False)),
            "part": str(c.get("part", "")).strip(),
            "description": str(c.get("description", "")).strip(),
            "tags": _normalize_tags(c.get("tags")),
            "hook_time": hook_time,
            "hook_time_rel": hook_time_rel,
            "hook_dur": hook_dur,
            "_debug": {
                "q_start": q_start, "sim_start": sim_start,
                "q_end": q_end, "sim_end": sim_end,
                "q_hook": q_hook, "sim_hook": sim_hook,
                "hook_seg": hook_seg_hint, "hook_source": hook_source,
                "hook_time": hook_time, "hook_time_rel": hook_time_rel,
                "hook_dur": hook_dur, "hook_word_i": hook_word_i,
                "hook_text": hook_text,
            }
        })
        
        current_seg = end_idx + 1
        if current_seg >= len(segments): break

    # Смысловая нарезка LLM — основная. Дальше только страховки:
    # 1) убираем дыры/перекрытия между главами;
    # 2) склеиваем слишком короткие эпизоды;
    # 3) длинные главы делим на равные серии по ≤ MAX_CLIP_SEC.
    clips = _normalize_coverage(clips, segments)
    for c in clips:
        _ensure_hook(c, segments, flat_text, word_times)
    clips = _merge_short_clips(clips, segments, flat_text, word_times)
    clips = _split_long_clips(clips, segments, flat_text, word_times)

    # Все финальные разрезы — в середине паузы между словами, а не на краю
    # слова: и границы клипов, и границы хука.
    for c in clips:
        _snap_clip_edges(c, word_to_seg, word_times)
    for c in clips:
        _snap_hook_edges(c, word_times)
    for c in clips:
        _drop_leading_hook(c)

    signature = split_signature()
    for c in clips:
        c["split_version"] = signature

    return clips
