import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODEL_DIR = Path(os.getenv("NER_MODEL_DIR", BASE_DIR / "models" / "ner_transformer"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
INDEX_FILE = Path(os.getenv("INDEX_FILE", DATA_DIR / "index.json"))
EXTERNAL_AI_URL = os.getenv("EXTERNAL_AI_URL", "").strip()
EXTERNAL_AI_KEY = os.getenv("EXTERNAL_AI_KEY", "").strip()
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "20"))
UNKNOWN_SEMANTIC_THRESHOLD = float(os.getenv("UNKNOWN_SEMANTIC_THRESHOLD", "0.875"))
UNKNOWN_SCORE_GAP = float(os.getenv("UNKNOWN_SCORE_GAP", "0.10"))
AI_SERVICE_API_KEY = os.getenv("AI_SERVICE_API_KEY", "").strip()
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small").strip()
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu").strip()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ar").strip() or None
WHISPER_CACHE_DIR = Path(os.getenv("WHISPER_CACHE_DIR", DATA_DIR / "whisper-cache"))
MAX_AUDIO_UPLOAD_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", str(15 * 1024 * 1024)))
WHISPER_PRELOAD = os.getenv("WHISPER_PRELOAD", "false").strip().lower() in {"1", "true", "yes"}

# Image search. The artifacts ship inside the image at app/vision/artifacts, so the
# default path is correct in the container and on a plain checkout.
VISION_ARTIFACTS_DIR = Path(os.getenv("VISION_ARTIFACTS_DIR", BASE_DIR / "app" / "vision" / "artifacts"))
VISION_SIGLIP = os.getenv("VISION_SIGLIP", "true").strip().lower() in {"1", "true", "yes"}
VISION_SIGLIP_MODEL = os.getenv("VISION_SIGLIP_MODEL", "google/siglip-base-patch16-224").strip()
MAX_IMAGE_UPLOAD_BYTES = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(15 * 1024 * 1024)))
