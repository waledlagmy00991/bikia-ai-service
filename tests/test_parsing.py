"""The parsed query the image route hands the engine, built from real text."""

from app.smart_search import load_all_concepts, understand_query


def _parse(text, nlp):
    return understand_query(text, nlp, load_all_concepts())


def test_material_and_city(stub_nlp):
    parsed = _parse("حديد تسليح القاهرة", stub_nlp)
    assert "iron_steel" in parsed["concepts"]
    assert any("cairo" in term for term in parsed["location_terms"])


def test_article_form_is_understood(stub_nlp):
    assert "iron_steel" in _parse("الحديد", stub_nlp)["concepts"]


def test_condition_word_maps_to_the_engine_value(stub_nlp):
    assert _parse("نحاس خردة", stub_nlp)["condition"] == "scrap"
    assert _parse("حديد مستعمل", stub_nlp)["condition"] == "used"


def test_price_ceiling(stub_nlp):
    parsed = _parse("حديد اقل من 5000 جنيه", stub_nlp)
    assert parsed["max_price"] == 5000


def test_unknown_words_produce_no_concept(stub_nlp):
    assert _parse("حاجة غريبة خالص", stub_nlp)["concepts"] == []


def test_every_vision_family_has_a_queryable_term(stub_nlp):
    from app.materials_taxonomy import VISION_FAMILIES, concept_for_vision_family, terms_for

    for family in VISION_FAMILIES:
        concept = concept_for_vision_family(family)
        arabic = [term for term in terms_for(concept) if not term.isascii()]
        assert arabic, family
        assert concept in _parse(arabic[0], stub_nlp)["concepts"], (family, arabic[0])
