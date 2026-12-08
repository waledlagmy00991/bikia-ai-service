"""When nothing matches exactly, the engine relaxes one condition at a time and
says which one it relaxed. The order is condition, place, price, then all three."""

import numpy as np

from app.engine import SearchEngine
from app.smart_search import load_all_concepts, listing_to_passage, normalize_arabic

CONCEPTS = load_all_concepts()


class FakeEmbedder:
    def encode(self, texts, **_kwargs):
        # SentenceTransformer returns one vector for one string, a matrix for a list.
        if isinstance(texts, str):
            return np.ones(4, dtype=np.float32)
        return np.ones((len(texts), 4), dtype=np.float32)


def _engine(listings):
    engine = object.__new__(SearchEngine)
    engine.embedder = FakeEmbedder()
    engine._pending_listings = []
    engine.records = {
        item["id"]: {"listing": item, "vector": [1.0, 0.0, 0.0, 0.0]} for item in listings
    }
    return engine


def _parsed(**overrides):
    parsed = {
        "concepts": ["iron_steel"],
        "all_concepts": CONCEPTS,
        "concept_terms": {name: value["terms"] for name, value in CONCEPTS.items()},
        "semantic_query": "حديد تسليح",
        "embed_query": "حديد",
        "condition": "new",
        "location_terms": ["cairo", "القاهره"],
        "min_price": None,
        "max_price": None,
        "min_qty": None,
    }
    parsed.update(overrides)
    return parsed


IRON_ALEX = {"id": "alex", "title": "حديد تسليح", "description": "حديد",
             "category": "steel", "condition": "new", "city": "الإسكندرية", "price": 35000}
IRON_CAIRO_USED = {"id": "used", "title": "حديد تسليح مستعمل", "description": "حديد",
                   "category": "steel", "condition": "used", "city": "القاهرة", "price": 30000}
IRON_CAIRO_NEW = {"id": "exact", "title": "حديد تسليح جديد", "description": "حديد",
                  "category": "steel", "condition": "new", "city": "القاهرة", "price": 36000}


def test_exact_match_wins():
    engine = _engine([IRON_ALEX, IRON_CAIRO_USED, IRON_CAIRO_NEW])
    exact, alternatives, reason = engine._run_pipeline(_parsed(), 5)
    assert [row["listing_id"] for row in exact] == ["exact"]
    assert alternatives == [] and reason is None


def test_condition_is_relaxed_first():
    engine = _engine([IRON_ALEX, IRON_CAIRO_USED])
    exact, alternatives, reason = engine._run_pipeline(_parsed(), 5)
    assert exact == []
    assert [row["listing_id"] for row in alternatives] == ["used"]
    assert reason.startswith("مفيش نفس الحالة")


def test_place_is_relaxed_second():
    engine = _engine([IRON_ALEX])
    exact, alternatives, reason = engine._run_pipeline(_parsed(), 5)
    assert exact == []
    assert [row["listing_id"] for row in alternatives] == ["alex"]
    assert reason.startswith("مفيش نفس المادة في المكان")


def test_a_listing_of_another_material_is_never_an_alternative():
    engine = _engine([{"id": "copper", "title": "سلك نحاس", "description": "نحاس",
                       "category": "copper", "condition": "new", "city": "القاهرة", "price": 90000}])
    exact, alternatives, reason = engine._run_pipeline(_parsed(), 5)
    assert exact == [] and alternatives == [] and reason is None


def test_parsed_override_reaches_the_pipeline(monkeypatch):
    """search(parsed_override=...) must use the given parse and skip the text parser."""
    engine = _engine([IRON_CAIRO_NEW])
    engine.nlp = object()
    monkeypatch.setattr(
        "app.engine.understand_query",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("the text parser was called")),
    )
    parsed = _parsed()
    parsed["source"] = "image_vision"
    result = engine.search("", 5, parsed)
    assert result["exact_listing_ids"] == ["exact"]
    assert result["parsed"]["source"] == "image_vision"
