"""The route: photo in, the engine's answer out, with the concept fixed by the photo."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import image_search as mod

IRON_ANALYSIS = {
    "family": "iron",
    "family_source": "siglip",
    "family_confidence": 0.988,
    "branch": "iron",
    "material": "iron",
    "form": "rebar",
    "rust": "light",
    "abstained": False,
    "production_validated": False,
    "message_ar": "الصورة شكلها حديد.",
}

ABSTAINED = {
    "family": None,
    "family_source": "siglip",
    "family_confidence": 0.11,
    "branch": "abstained",
    "material": None,
    "form": None,
    "rust": None,
    "abstained": True,
    "production_validated": False,
    "message_ar": "مش قادر أحدد الخامة من الصورة دي، محتاج صورة أقرب.",
}

SEARCH_RESULT = {
    "status": "MATCH_FOUND",
    "query": "حديد",
    "parsed": {"concepts": ["iron_steel"], "source": "image_vision"},
    "exact_listing_ids": ["L1"],
    "alternative_listing_ids": [],
    "results": [{"listing_id": "L1"}],
    "alternatives": [],
    "alt_reason": None,
    "missing_demand": None,
    "resolved_by": "image_vision",
    "api_status": None,
    "api_error": None,
    "learned": False,
    "learned_count": 0,
    "missing_count": 0,
}


class FakeEngine:
    nlp = staticmethod(lambda _text: SimpleNamespace(ents=[]))

    def __init__(self):
        self.calls = []

    def search(self, query, top_k, parsed=None):
        self.calls.append({"query": query, "top_k": top_k, "parsed": parsed})
        return dict(SEARCH_RESULT)


@pytest.fixture
def client(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(mod, "get_engine", lambda: engine)
    monkeypatch.setattr(mod, "analyze_image", lambda data: dict(IRON_ANALYSIS))
    app = FastAPI()
    app.include_router(mod.router)
    with TestClient(app) as test_client:
        yield test_client, engine


def _image():
    return {"image": ("photo.jpg", b"\xff\xd8\xff" + b"0" * 64, "image/jpeg")}


def test_photo_returns_listings_and_the_concept(client, auth_headers):
    test_client, engine = client
    response = test_client.post(
        "/ai/image-search",
        files=_image(),
        data={"city": "القاهرة", "condition": "used", "min_price": "1000"},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["concept"] == "iron_steel"
    assert body["exact_listing_ids"] == ["L1"]
    assert body["image"]["family"] == "iron"

    parsed = engine.calls[0]["parsed"]
    assert parsed["concepts"] == ["iron_steel"]
    assert parsed["condition"] == "used"
    assert parsed["min_price"] == 1000.0
    assert parsed["source"] == "image_vision"


def test_abstaining_photo_never_guesses_a_material(client, auth_headers, monkeypatch):
    test_client, engine = client
    monkeypatch.setattr(mod, "analyze_image", lambda data: dict(ABSTAINED))
    response = test_client.post("/ai/image-search", files=_image(), headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "NO_MATERIAL"
    assert body["concept"] is None
    assert body["exact_listing_ids"] == []
    assert engine.calls == []


def test_condition_accepts_arabic(client, auth_headers):
    test_client, engine = client
    response = test_client.post(
        "/ai/image-search", files=_image(), data={"condition": "خردة"}, headers=auth_headers
    )
    assert response.status_code == 200
    assert engine.calls[0]["parsed"]["condition"] == "scrap"


def test_unknown_condition_is_rejected(client, auth_headers):
    test_client, _ = client
    response = test_client.post(
        "/ai/image-search", files=_image(), data={"condition": "banana"}, headers=auth_headers
    )
    assert response.status_code == 422


def test_non_image_is_rejected(client, auth_headers):
    test_client, _ = client
    response = test_client.post(
        "/ai/image-search",
        files={"image": ("notes.txt", b"hello", "text/plain")},
        headers=auth_headers,
    )
    assert response.status_code == 415


def test_oversized_image_is_rejected(client, auth_headers, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(mod, "MAX_IMAGE_UPLOAD_BYTES", 8)
    response = test_client.post("/ai/image-search", files=_image(), headers=auth_headers)
    assert response.status_code == 413


def test_missing_key_is_rejected(client):
    test_client, _ = client
    response = test_client.post("/ai/image-search", files=_image())
    assert response.status_code == 401


def test_status_route_reports_the_vision_side(client, auth_headers, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(mod, "vision_status", lambda: {"ready": True, "family_step": "siglip"})
    response = test_client.get("/ai/image-search/status", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["ready"] is True
