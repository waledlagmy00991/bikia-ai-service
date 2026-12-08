"""The taxonomy is the contract between the vision families, the search
concepts and the backend category keys."""

import pytest

from app.materials_taxonomy import (
    CATEGORY_BY_CONCEPT,
    CATEGORY_KEY_BY_CONCEPT,
    MATERIALS,
    SEARCH_CONCEPTS,
    VISION_FAMILIES,
    concept_for_vision_family,
    detect_concepts,
    terms_for,
)


def test_every_vision_family_maps_to_a_concept():
    missing = [family for family in VISION_FAMILIES if concept_for_vision_family(family) is None]
    assert missing == []


def test_every_concept_has_the_engine_shape():
    for name, concept in SEARCH_CONCEPTS.items():
        assert concept["terms"], name
        assert isinstance(concept["exact_cats"], set), name
        assert isinstance(concept["parent_cats"], set), name


def test_every_concept_has_a_category_and_key():
    for name in SEARCH_CONCEPTS:
        assert CATEGORY_BY_CONCEPT.get(name), name
        assert CATEGORY_KEY_BY_CONCEPT.get(name), name


@pytest.mark.parametrize(
    "term, concept",
    [
        ("حديد", "iron_steel"),
        ("الحديد", "iron_steel"),
        ("نحاس", "copper"),
        ("الالومنيوم", "aluminum"),
        ("اسمنت", "cement"),
        ("رمل", "sand"),
        ("طوب", "brick"),
        ("سيراميك", "ceramic"),
        ("دهانات", "paint"),
    ],
)
def test_terms_reach_their_concept(term, concept):
    assert concept in detect_concepts(term)


def test_definite_article_forms_exist():
    """The service matched whole tokens, so "الحديد" found nothing at all."""
    assert "الحديد" in terms_for("iron_steel")
    assert "الرمل" in terms_for("sand")


def test_specific_materials_come_before_umbrellas():
    assert detect_concepts("بوية بلاستيك")[0] == "paint"
    assert detect_concepts("براميل بلاستيك")[0] in {"hdpe", "pet"}


def test_umbrellas_still_catch_their_own_words():
    assert "plastics_general" in detect_concepts("بلاستيك")
    assert "metals_general" in detect_concepts("معادن")


def test_vision_only_concepts_exist_for_the_new_families():
    for family in ("cement", "sand", "gravel", "brick", "ceramic", "paint"):
        concept = concept_for_vision_family(family)
        assert concept in MATERIALS
