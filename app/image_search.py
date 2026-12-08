"""POST /ai/image-search: a photo in, listings out.

The photo decides one thing only, which material it is. Condition, place and
price come from the request, and the existing engine does the matching, so the
image path cannot return a listing the text path would not.

Flow: validate the upload, run the vision cascade, map the family to a taxonomy
concept, build the same parsed query the text path builds, then hand it to
``SearchEngine.search`` through ``parsed_override``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .auth import require_api_key
from .config import MAX_IMAGE_UPLOAD_BYTES
from .materials_taxonomy import MATERIALS, concept_for_vision_family
from .schemas import SearchResponse
from .smart_search import CONDITION_MAP, load_all_concepts, normalize_arabic, understand_query
from .vision import VisionUnavailable, analyze_image, vision_status

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "image/heif": ".heif",
}
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
CONDITIONS = {"new", "used", "scrap"}


class ImageInfo(BaseModel):
    family: Optional[str] = None
    family_source: str
    family_confidence: float
    form: Optional[str] = None
    rust: Optional[str] = None
    material: Optional[str] = None
    message_ar: Optional[str] = None
    abstained: bool = False
    production_validated: bool = False


class ImageSearchResponse(SearchResponse):
    concept: Optional[str] = None
    image: ImageInfo


def get_engine():
    """The engine main.py builds in its lifespan hook."""
    from . import main

    return main.engine


def _normalize_condition(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = str(value).strip()
    lowered = cleaned.lower()
    if lowered in CONDITIONS:
        return lowered
    mapped = CONDITION_MAP.get(normalize_arabic(cleaned)) or CONDITION_MAP.get(cleaned)
    if mapped:
        return mapped
    raise HTTPException(status_code=422, detail=f"Unknown condition: {cleaned}")


def _build_parsed(
    engine: Any,
    concept: str,
    *,
    condition: Optional[str],
    city: Optional[str],
    governorate: Optional[str],
    min_price: Optional[float],
    max_price: Optional[float],
) -> Dict[str, Any]:
    """The parsed query the engine expects, with the concept fixed by the photo."""
    concepts = load_all_concepts()
    terms = list((concepts.get(concept) or {}).get("terms") or [])
    arabic_terms = [term for term in terms if not term.isascii()]
    anchor = arabic_terms[0] if arabic_terms else str(MATERIALS.get(concept, {}).get("name_ar") or concept)

    parts = [anchor]
    if condition:
        parts.append(condition)
    if governorate:
        parts.append(governorate)
    if city:
        parts.append(city)

    parsed = understand_query(" ".join(parts), engine.nlp, concepts)
    parsed["concepts"] = [concept]
    parsed["semantic_query"] = anchor
    parsed["embed_query"] = " ".join(
        dict.fromkeys([anchor] + [term for term in terms[:6] if term.isascii()])
    )
    parsed["source"] = "image_vision"
    if condition:
        parsed["condition"] = condition
    if min_price is not None:
        parsed["min_price"] = float(min_price)
    if max_price is not None:
        parsed["max_price"] = float(max_price)
    return parsed


def _no_material(analysis: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": "NO_MATERIAL",
        "query": "",
        "parsed": {"source": "image_vision", "concepts": [], "semantic_query": ""},
        "exact_listing_ids": [],
        "alternative_listing_ids": [],
        "results": [],
        "alternatives": [],
        "alt_reason": None,
        "missing_demand": None,
        "resolved_by": "image_vision",
        "api_status": None,
        "api_error": None,
        "learned": False,
        "learned_count": 0,
        "missing_count": 0,
        "concept": None,
        "image": analysis,
    }


@router.post("/ai/image-search", response_model=ImageSearchResponse)
async def image_search(
    image: UploadFile = File(...),
    city: Optional[str] = Form(None),
    governorate: Optional[str] = Form(None),
    condition: Optional[str] = Form(None),
    min_price: Optional[float] = Form(None),
    max_price: Optional[float] = Form(None),
    top_k: int = Form(20, ge=1, le=100),
    _: None = Depends(require_api_key),
):
    engine = get_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="AI engine is not ready")

    media_type = (image.content_type or "").split(";", 1)[0].lower()
    suffix = ALLOWED_IMAGE_TYPES.get(media_type)
    supplied_suffix = ("." + image.filename.rsplit(".", 1)[-1].lower()) if image.filename and "." in image.filename else ""
    if suffix is None and supplied_suffix in ALLOWED_IMAGE_SUFFIXES:
        suffix = supplied_suffix
    if suffix is None:
        raise HTTPException(status_code=415, detail="Unsupported image format")

    try:
        data = await image.read()
    finally:
        await image.close()
    if not data:
        raise HTTPException(status_code=400, detail="Image file is empty")
    if len(data) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image file is too large")

    normalized_condition = _normalize_condition(condition)

    try:
        analysis = await run_in_threadpool(analyze_image, data)
    except VisionUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Vision model is unavailable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=f"Unreadable image: {exc}") from exc

    concept = concept_for_vision_family(analysis.get("family") or "")
    if analysis.get("abstained") or not concept:
        return _no_material(analysis)

    parsed = _build_parsed(
        engine,
        concept,
        condition=normalized_condition,
        city=city,
        governorate=governorate,
        min_price=min_price,
        max_price=max_price,
    )
    result = await run_in_threadpool(engine.search, parsed["semantic_query"], top_k, parsed)
    result["concept"] = concept
    result["image"] = analysis
    return result


@router.get("/ai/image-search/status")
def image_search_status(_: None = Depends(require_api_key)):
    return vision_status()
