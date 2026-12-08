from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel

from .config import (
    WHISPER_CACHE_DIR,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL_SIZE,
)


SEARCH_VOCABULARY_PROMPT = (
    "استعلام بحث في سوق صناعي مصري. مواد مثل الحديد والصلب والنحاس والألومنيوم، "
    "الخردة والسكراب والبلاستيك والورق والخشب والزجاج والمعدات. "
    "أماكن مثل القاهرة والإسكندرية والعاشر من رمضان والسادس من أكتوبر وبرج العرب."
)


@lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    WHISPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        download_root=WHISPER_CACHE_DIR.as_posix(),
    )


def transcribe_file(path: str | Path) -> dict:
    model = get_whisper_model()
    segments, info = model.transcribe(
        str(path),
        language=WHISPER_LANGUAGE,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=SEARCH_VOCABULARY_PROMPT,
    )
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
    if not text:
        return {"text": "", "language": info.language, "duration_seconds": info.duration}
    return {
        "text": text,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_seconds": round(float(info.duration), 2),
    }
