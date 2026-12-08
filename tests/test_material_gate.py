"""The material gate: a query for one material never returns another."""

from app.smart_search import filter_candidates, listing_matches_concepts, load_all_concepts

CONCEPTS = load_all_concepts()

LISTINGS = [
    {"id": "iron", "title": "سيخ حديد تسليح", "description": "حديد", "category": "steel",
     "condition": "new", "city": "القاهرة", "price": 35000},
    {"id": "copper", "title": "سلك نحاس", "description": "نحاس أحمر", "category": "copper",
     "condition": "scrap", "city": "الإسكندرية", "price": 90000},
    {"id": "cement", "title": "شكاير أسمنت", "description": "أسمنت بورتلاندي", "category": "cement",
     "condition": "new", "city": "القاهرة", "price": 120},
    {"id": "wood", "title": "ألواح خشب", "description": "خشب موسكي", "category": "Wood",
     "condition": "new", "city": "المنصورة", "price": 8000},
]


def _matched(concept):
    return [
        item["id"] for item in LISTINGS
        if listing_matches_concepts(item, [concept], CONCEPTS)
    ]


def test_iron_does_not_reach_copper_or_wood():
    assert _matched("iron_steel") == ["iron"]


def test_cement_reaches_only_cement():
    assert _matched("cement") == ["cement"]


def test_plastics_do_not_reach_cement():
    assert _matched("plastics_general") == []


def test_metals_umbrella_reaches_both_metals():
    assert sorted(_matched("metals_general")) == ["copper", "iron"]


def test_filter_candidates_respects_condition_and_place():
    parsed = {
        "min_price": None, "max_price": None, "condition": "scrap",
        "min_qty": None, "location_terms": ["cairo", "القاهره"],
    }
    indices = list(range(len(LISTINGS)))
    assert filter_candidates(LISTINGS, indices, parsed) == []

    parsed["location_terms"] = []
    assert filter_candidates(LISTINGS, indices, parsed) == [1]


def test_filter_candidates_respects_the_price_ceiling():
    parsed = {
        "min_price": None, "max_price": 500, "condition": None,
        "min_qty": None, "location_terms": [],
    }
    assert filter_candidates(LISTINGS, list(range(len(LISTINGS))), parsed) == [2]
