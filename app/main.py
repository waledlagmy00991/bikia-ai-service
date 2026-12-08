from contextlib import asynccontextmanager
import os
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .auth import require_api_key
from .config import MAX_AUDIO_UPLOAD_BYTES, WHISPER_PRELOAD
from .engine import SearchEngine
from .image_search import router as image_search_router
from .schemas import IndexRequest, SearchRequest, SearchResponse
from .voice import get_whisper_model, transcribe_file


engine: SearchEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = SearchEngine()
    if WHISPER_PRELOAD:
        await run_in_threadpool(get_whisper_model)
    yield
    engine = None


app = FastAPI(title="Bikia AI Search Service", version="0.3.0", lifespan=lifespan)
app.include_router(image_search_router)


@app.get("/health")
def health():
    return {
        "ok": True,
        "indexed_listings": len(engine.records) + len(engine._pending_listings) if engine else 0,
    }


@app.post("/ai/search", response_model=SearchResponse)
def search(request: SearchRequest, _: None = Depends(require_api_key)):
    if engine is None:
        raise HTTPException(status_code=503, detail="AI engine is not ready")
    # The caller's listings are the only candidates. The shared store is written here so that
    # /ai/image-search keeps working, but it is never read by this endpoint, so an id from an
    # earlier request cannot come back.
    return engine.search(
        request.query,
        request.top_k,
        listings=request.listings or [],
        remember=True,
    )


@app.post("/ai/index-listing")
def index_listing(request: IndexRequest, _: None = Depends(require_api_key)):
    if engine is None:
        raise HTTPException(status_code=503, detail="AI engine is not ready")
    engine.index(request.listing)
    return {"ok": True, "listing_id": request.listing.id}


@app.delete("/ai/index-listing/{listing_id}")
def delete_listing(listing_id: str, _: None = Depends(require_api_key)):
    if engine is None:
        raise HTTPException(status_code=503, detail="AI engine is not ready")
    return {"ok": engine.delete(listing_id), "listing_id": listing_id}


@app.post("/ai/transcribe")
@app.post("/ai/voice-search")
async def transcribe_search_audio(
    audio: UploadFile = File(...),
    _: None = Depends(require_api_key),
):
    allowed_types = {
        "audio/webm": ".webm",
        "audio/mp4": ".mp4",
        "audio/ogg": ".ogg",
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/aac": ".aac",
        "audio/x-m4a": ".m4a",
    }
    media_type = (audio.content_type or "").split(";", 1)[0].lower()
    suffix = allowed_types.get(media_type)
    supplied_suffix = Path(audio.filename or "").suffix.lower()
    if suffix is None and supplied_suffix in {".webm", ".mp4", ".ogg", ".mp3", ".wav", ".aac", ".m4a"}:
        suffix = supplied_suffix
    if suffix is None:
        raise HTTPException(status_code=415, detail="Unsupported audio format")

    temp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(prefix="bikia-audio-", suffix=suffix, delete=False) as temp_file:
            temp_path = temp_file.name
            while chunk := await audio.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_AUDIO_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Audio file is too large")
                temp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Audio file is empty")

        try:
            transcript = await run_in_threadpool(transcribe_file, temp_path)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Whisper transcription is unavailable") from exc

        if not transcript["text"]:
            raise HTTPException(status_code=422, detail="No speech was detected")
        return transcript
    finally:
        await audio.close()
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
