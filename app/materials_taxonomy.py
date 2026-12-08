"""Unified material taxonomy for BIKIA: vision families, search concepts, backend keys.

One file, three consumers:
  - the vision model (models/computer-vision) speaks 12 families
  - the search service (bikia-ai-service, app/smart_search.py) speaks concepts
  - the Express backend speaks category keys

This module is the single mapping between them. It is pure stdlib, no imports from
either service, so it can be copied into both repos and into the backend as-is.

Drop-in for app/smart_search.py:

    from materials_taxonomy import SEARCH_CONCEPTS as BASE_MATERIAL_CONCEPTS

Drop-in for app/engine.py:

    from materials_taxonomy import CATEGORY_BY_CONCEPT as DEFAULT_CATEGORY_BY_CONCEPT
    from materials_taxonomy import CATEGORY_KEY_BY_CONCEPT as DEFAULT_CATEGORY_KEY_BY_CONCEPT

The concept shape is the one the engine already loads: {"terms", "exact_cats",
"parent_cats"}. Everything else on an entry is for humans, the backend and the
vision handoff; the engine ignores it.

Run `python3 materials_taxonomy.py` to validate the file, print the table and write
materials_taxonomy.json next to it.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Vision side, copied from models/computer-vision/app/main.py so the two cannot
# drift silently. Keep in sync with FAMILIES there.
# ---------------------------------------------------------------------------

VISION_FAMILIES = [
    "iron", "copper", "aluminium", "wood", "cement", "sand", "gravel",
    "brick", "ceramic", "plastic", "glass", "paint",
]

# The vision model's form head only runs on iron.
VISION_FORM_TO_TERM = {
    "rebar": "سيخ تسليح",
    "pipe": "ماسورة",
    "sheet": "صاج",
    "beam": "كمرة أو زاوية",
    "wire": "سلك",
    "scrap": "خردة",
    "object": "قطعة حديد",
}
VISION_RUST_TO_AR = {
    "none": "مفيش صدأ باين",
    "light": "صدأ خفيف",
    "medium": "صدأ متوسط",
    "heavy": "صدأ كتير",
}

# ---------------------------------------------------------------------------
# Conditions. These are listing conditions, not materials. They stay out of the
# material terms on purpose: "خردة" describes a condition, so a query for خردة
# must not be read as a material.
# ---------------------------------------------------------------------------

CONDITIONS = {
    "scrap": {
        "label_ar": "خردة / سكراب",
        "terms": ["سكراب", "خردة", "خرده", "كسر", "هالك", "بواقي", "فضلات",
                  "نشارة", "رايش", "مقصوص", "scrap"],
    },
    "used": {
        "label_ar": "مستعمل",
        "terms": ["مستعمل", "مستعمله", "مستعملة", "قديم", "قديمة", "استعمال",
                  "كسر زيرو", "used"],
    },
    "new": {
        "label_ar": "جديد",
        "terms": ["جديد", "جديدة", "زيرو", "new"],
    },
}

# ---------------------------------------------------------------------------
# Materials. Order matters only for detection priority: umbrellas are checked in
# dict order, so leaves come before the umbrella that would also match them.
# ---------------------------------------------------------------------------

MATERIALS = {
    # ---- metals ----------------------------------------------------------
    "iron_steel": {
        "terms": ["حديد", "صلب", "تسليح", "حديد تسليح", "صاج", "ستيل", "زهر",
                  "أسياخ", "سيخ", "سلك حديد", "كمرة", "كمر", "زاوية",
                  "ماسورة حديد", "مواسير حديد", "خردة حديد", "سكراب حديد",
                  "ستانلس", "ستانلس ستيل", "صفيح", "لفة صاج",
                  "iron", "steel", "rebar", "stainless", "sheet metal"],
        "exact_cats": {"steel"},
        "parent_cats": {"metals"},
        "category": "Steel",
        "category_key": "steel",
        "vision_family": "iron",
        "kind": "material",
        "units": ["طن", "كيلو", "سيخ", "لفة", "قطعة"],
        "forms": ["سيخ تسليح", "ماسورة", "صاج", "كمرة", "زاوية", "سلك", "خردة"],
        "note_ar": "الحديد والصلب في إعلان واحد. ستانلس وزهر داخل نفس المفهوم لأن المشتري بيكتبهم كحديد.",
    },
    "copper": {
        "terms": ["نحاس", "نحاس أحمر", "نحاس أصفر", "صفر", "برونز", "سلك نحاس",
                  "بارات نحاس", "لفة نحاس", "خردة نحاس", "copper", "brass", "bronze"],
        "exact_cats": {"copper"},
        "parent_cats": {"metals"},
        "category": "Copper",
        "category_key": "copper",
        "vision_family": "copper",
        "kind": "material",
        "units": ["طن", "كيلو", "لفة"],
        "forms": ["سلك", "بارة", "صاج", "خردة"],
        "note_ar": "النحاس الأصفر (صفر/براص) والبرونز سبائك مش نحاس أحمر. اتحطوا هنا مؤقتًا لحد ما يتقرر غير كده.",
    },
    "aluminum": {
        "terms": ["ألومنيوم", "ألمنيوم", "ألوميتال", "كانز", "سلك ألومنيوم",
                  "قطاعات ألومنيوم", "خردة ألومنيوم",
                  "aluminum", "aluminium", "alu"],
        "exact_cats": {"aluminum"},
        "parent_cats": {"metals"},
        "category": "Aluminum",
        "category_key": "aluminum",
        "vision_family": "aluminium",
        "kind": "material",
        "units": ["طن", "كيلو", "قطعة"],
        "forms": ["قطاع", "سلك", "صاج", "كانز", "خردة"],
        "note_ar": "كانز المشروبات ألومنيوم، لكن كانز الأكل صفيح. الكلمة لوحدها ملتبسة.",
    },
    "metals_general": {
        "terms": ["معادن", "معدن", "فلز", "فلزات", "metals", "metal"],
        "exact_cats": {"metals", "steel", "copper", "aluminum"},
        "parent_cats": set(),
        "category": "Metals",
        "category_key": "metals",
        "vision_family": None,
        "kind": "umbrella",
        "units": ["طن", "كيلو"],
        "forms": [],
        "note_ar": "مظلة مش خامة. البحث بمعادن يرجع الحديد والنحاس والألومنيوم.",
    },

    # ---- plastics --------------------------------------------------------
    "hdpe": {
        "terms": ["براميل", "برميل بلاستيك", "جراكن", "جركن", "هاي دينستي",
                  "خردة براميل", "خرز hdpe", "hdpe", "pe100", "pe80"],
        "exact_cats": {"hdpe"},
        "parent_cats": {"plastics"},
        "category": "HDPE",
        "category_key": "hdpe",
        "vision_family": None,
        "kind": "material",
        "units": ["طن", "كيلو", "قطعة"],
        "forms": ["برميل", "جركن", "خرز", "كسر"],
        "note_ar": "البراميل والجراكن هي الشكل اللي البايع بيكتب بيه HDPE في مصر.",
    },
    "pet": {
        "terms": ["أزايز", "أزازة", "قوارير", "زجاجات بلاستيك", "خردة pet",
                  "pet bottles", "pet"],
        "exact_cats": {"pet"},
        "parent_cats": {"plastics"},
        "category": "PET",
        "category_key": "pet",
        "vision_family": None,
        "kind": "material",
        "units": ["طن", "كيلو", "بالة"],
        "forms": ["أزازة", "قارورة", "بالة", "فلاكين"],
        "note_ar": "أزايز المياه والغازيات. كلمة بت اتشالت لأنها قصيرة وتتلخبط.",
    },
    "plastics_general": {
        "terms": ["بلاستيك", "بوليمر", "حبيبات", "خرز", "نايلون", "بولي",
                  "بلاستيك خام", "كسر بلاستيك", "pvc", "pp", "ldpe",
                  "plastic", "plastics", "polymer"],
        "exact_cats": {"plastics", "hdpe", "pet"},
        "parent_cats": set(),
        "category": "Plastics",
        "category_key": "plastics",
        "vision_family": "plastic",
        "kind": "umbrella",
        "units": ["طن", "كيلو"],
        "forms": ["حبيبات", "كسر", "خرز"],
        "note_ar": "مظلة. موديل الرؤية بيقول بلاستيك وخلاص (أضعف عائلة عنده)، فالتفصيل HDPE/PET لازم يجي من النص.",
    },

    # ---- wood, glass, paper, leather ------------------------------------
    "wood": {
        "terms": ["خشب", "أخشاب", "طبليات", "بالتات", "بالتة", "زان", "تيك",
                  "موسكي", "أبلكاش", "كونتر", "mdf", "خشب سويدي", "خشب أبيض",
                  "كمر خشب", "wood", "timber", "plywood", "pallet", "pallets"],
        "exact_cats": {"wood"},
        "parent_cats": set(),
        "category": "Wood",
        "category_key": "wood",
        "vision_family": "wood",
        "kind": "material",
        "units": ["متر مكعب", "لوح", "بالتة", "طن", "متر"],
        "forms": ["لوح", "بالتة", "كمرة", "ألواح", "أبلكاش"],
        "note_ar": "زان وتيك وموسكي أنواع خشب متعارف عليها في السوق المصري.",
    },
    "glass": {
        "terms": ["زجاج", "قزاز", "بلور", "كريستال", "زجاج سيكوريت",
                  "كسر زجاج", "زجاج مكسور", "glass"],
        "exact_cats": {"glass"},
        "parent_cats": set(),
        "category": "Glass",
        "category_key": "glass",
        "vision_family": "glass",
        "kind": "material",
        "units": ["طن", "متر مربع", "قطعة"],
        "forms": ["لوح", "كسر", "زجاج سيكوريت"],
        "note_ar": "قزاز هي اللفظ الدارج في مصر.",
    },
    "paper": {
        "terms": ["ورق", "ورق أبيض", "كرتون", "كراتين", "دشت", "كرتون مضلع",
                  "ورق كرافت", "paper", "cardboard", "pulp"],
        "exact_cats": {"paper & cardboard"},
        "parent_cats": set(),
        "category": "Paper & Cardboard",
        "category_key": "paper & cardboard",
        "vision_family": None,
        "kind": "material",
        "units": ["طن", "كيلو", "بالة"],
        "forms": ["بالة", "رول", "كرتونة"],
        "note_ar": "دشت = ورق كرتون خام عند تجار الخردة.",
    },
    "leather": {
        "terms": ["جلد", "جلود", "قصاقيص جلد", "جلد طبيعي", "leather", "hides"],
        "exact_cats": {"leather"},
        "parent_cats": set(),
        "category": "Leather",
        "category_key": "leather",
        "vision_family": None,
        "kind": "material",
        "units": ["كيلو", "طن", "قدم مربع"],
        "forms": ["قصاصة", "جلد خام", "فينو"],
        "note_ar": "الجلد الصناعي (PU) مش داخل هنا؛ ده منتج مختلف.",
    },

    # ---- equipment and textiles -----------------------------------------
    "machinery": {
        "terms": ["معدات", "معدات صناعية", "ماكينات", "ماكينة", "مكن", "غيار",
                  "قطع غيار", "خط إنتاج", "مكبس", "كمبروسر",
                  "cnc", "machinery", "equipment", "machine", "machines",
                  "spare parts"],
        "exact_cats": {"industrial equipment"},
        "parent_cats": set(),
        "category": "Industrial Equipment",
        "category_key": "industrial equipment",
        "vision_family": None,
        "kind": "material",
        "units": ["قطعة", "طقم", "كيلو"],
        "forms": ["ماكينة", "خط إنتاج", "مكبس", "قطعة غيار"],
        "note_ar": "مش خامة، لكن البايع بيكتبها في نفس السوق فبتتعامل كإعلان زيها زي الخامات.",
    },
    "textiles": {
        "terms": ["قماش", "أقمشة", "نسيج", "غزل", "قطن", "رولات قماش",
                  "قصاصات قماش", "ملابس مستعملة",
                  "textiles", "textile", "fabric", "cotton"],
        "exact_cats": set(),
        "parent_cats": {"others"},
        "category": "Others",
        "category_key": "others",
        "vision_family": None,
        "kind": "material",
        "units": ["طن", "كيلو", "رول", "بالة"],
        "forms": ["رول", "بالة", "قصاصة"],
        "note_ar": "بيتصنف Others في الباك إند دلوقتي. لو الفئة دي كبرت، ليها فئة لوحدها.",
    },

    # ---- building materials: named by vision, missing from search -------
    "cement": {
        "terms": ["أسمنت", "أسمنت بورتلاندي", "أسمنت أبيض", "أسمنت رمادي",
                  "شكاير أسمنت", "خرسانة", "خرسانة جاهزة",
                  "cement", "concrete", "portland"],
        "exact_cats": {"cement"},
        "parent_cats": {"building materials"},
        "category": "Cement",
        "category_key": "cement",
        "vision_family": "cement",
        "kind": "material",
        "units": ["طن", "شيكارة", "كيلو"],
        "forms": ["شيكارة", "سايب", "خرسانة جاهزة"],
        "note_ar": "الأسمنت بيتكتب شكارة (٥٠ كيلو) أو طن. الخرسانة الجاهزة منتج تاني بس البايع بيكتبها في نفس الباب.",
    },
    "sand": {
        "terms": ["رمل", "رملة", "رمل مغسول", "رمل بناء", "رمل زجاجي",
                  "كوارتز", "sand", "silica sand"],
        "exact_cats": {"sand"},
        "parent_cats": {"building materials"},
        "category": "Sand",
        "category_key": "sand",
        "vision_family": "sand",
        "kind": "material",
        "units": ["متر مكعب", "نقلة", "طن"],
        "forms": ["نقلة", "رمل مغسول", "رمل خشن", "رمل ناعم"],
        "note_ar": "الوحدة الغالبة نقلة أو متر مكعب، مش طن.",
    },
    "gravel": {
        "terms": ["زلط", "حصى", "بحص", "زلط مكسر", "سن 1", "سن 2",
                  "gravel", "aggregate", "crushed stone"],
        "exact_cats": {"gravel"},
        "parent_cats": {"building materials"},
        "category": "Gravel",
        "category_key": "gravel",
        "vision_family": "gravel",
        "kind": "material",
        "units": ["متر مكعب", "نقلة", "طن"],
        "forms": ["سن 1", "سن 2", "زلط مكسر"],
        "note_ar": "كلمة سن لوحدها اتشالت: معناها الحسنة/السنة في كلام كتير، فبتعمل نتايج غلط. سيبت سن 1 وسن 2.",
    },
    "brick": {
        "terms": ["طوب", "طوب طفلي", "طوب أحمر", "طوب أسمنتي", "بلوك",
                  "طوب أبيض", "طوب حراري", "brick", "bricks", "block"],
        "exact_cats": {"brick"},
        "parent_cats": {"building materials"},
        "category": "Brick",
        "category_key": "brick",
        "vision_family": "brick",
        "kind": "material",
        "units": ["ألف طوبة", "متر مربع", "قطعة"],
        "forms": ["طوب طفلي", "بلوك أسمنتي", "طوب حراري", "طوب أبيض"],
        "note_ar": "الطفلي هو الطوب الأحمر المحروق، والبلوك هو الأسمنتي المجوف.",
    },
    "ceramic": {
        "terms": ["سيراميك", "بلاط", "بورسلين", "سيراميك أرضيات",
                  "سيراميك حوائط", "أدوات صحية",
                  "ceramic", "ceramics", "tiles", "porcelain"],
        "exact_cats": {"ceramic"},
        "parent_cats": {"building materials"},
        "category": "Ceramic",
        "category_key": "ceramic",
        "vision_family": "ceramic",
        "kind": "material",
        "units": ["متر مربع", "كرتونة", "قطعة"],
        "forms": ["بلاطة", "كرتونة", "أدوات صحية"],
        "note_ar": "بلاط وسيراميك وبورسلين نفس الباب عند المشتري.",
    },
    "paint": {
        "terms": ["دهان", "دهانات", "بوية", "دهان بلاستيك", "دهان زيتي",
                  "ورنيش", "معجون", "paint", "paints", "varnish", "putty"],
        "exact_cats": {"paint"},
        "parent_cats": {"building materials"},
        "category": "Paint",
        "category_key": "paint",
        "vision_family": "paint",
        "kind": "material",
        "units": ["بستلة", "جالون", "كيلو", "برميل"],
        "forms": ["بستلة", "جالون", "علبة"],
        "note_ar": "الورنيش والمعجون مش دهان بالمعنى الدقيق، بس بيتباعوا في نفس الباب.",
    },
}

# ---------------------------------------------------------------------------
# Derived views. The engine reads only these three keys per concept.
# ---------------------------------------------------------------------------

CATEGORY_BY_CONCEPT = {k: v["category"] for k, v in MATERIALS.items()}
CATEGORY_KEY_BY_CONCEPT = {k: v["category_key"] for k, v in MATERIALS.items()}

VISION_FAMILY_TO_CONCEPT = {
    v["vision_family"]: k for k, v in MATERIALS.items() if v.get("vision_family")
}

#: concepts the vision model can produce a family for
CONCEPTS_WITH_VISION = {k for k, v in MATERIALS.items() if v.get("vision_family")}
#: concepts only the text side knows
CONCEPTS_TEXT_ONLY = {k for k, v in MATERIALS.items() if not v.get("vision_family")}


def _with_definite_article(term: str) -> list[str]:
    """Egyptian buyers write "الحديد" as often as "حديد".

    The engine matches whole tokens, so a bare term never matches the article
    form. Single-word Arabic terms get an "ال" variant here; multi-word phrases
    are left alone because "ال" on the first word reads unnatural.
    """
    if not term or " " in term or term.startswith("ال"):
        return []
    if not re.search(r"[\u0600-\u06FF]", term):
        return []
    return ["ال" + term]


def build_search_concepts() -> dict:
    """Build the engine-shaped dict in priority order.

    Priority order matters twice in the service: `parsed["concepts"][0]` decides the
    category of a missing demand, and `listing_matches_concepts` accepts a listing that
    matches any concept. So specific materials come first and umbrellas (metals,
    plastics) come last: a query like "بوية بلاستيك" must read as paint, not plastic.
    """
    order = [k for k, v in MATERIALS.items() if v["kind"] != "umbrella"]
    order += [k for k, v in MATERIALS.items() if v["kind"] == "umbrella"]
    concepts = {}
    for key in order:
        entry = MATERIALS[key]
        terms = []
        for term in entry["terms"]:
            terms.append(term)
            terms.extend(_with_definite_article(term))
        concepts[key] = {
            "terms": list(dict.fromkeys(terms)),
            "exact_cats": set(entry["exact_cats"]),
            "parent_cats": set(entry["parent_cats"]),
        }
    return concepts


SEARCH_CONCEPTS = build_search_concepts()


def normalize_arabic(text: str) -> str:
    """Same normalisation the search service uses, so term checks here match it."""
    text = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    text = re.sub(r"[أإآ]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    return text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))


def concept_for_vision_family(family: str) -> str | None:
    return VISION_FAMILY_TO_CONCEPT.get(str(family or "").strip().lower())


def concept_for_category_key(category_key: str) -> str | None:
    key = str(category_key or "").strip().lower()
    for concept, value in CATEGORY_KEY_BY_CONCEPT.items():
        if value == key:
            return concept
    return None


def terms_for(concept: str) -> list[str]:
    return list(SEARCH_CONCEPTS[concept]["terms"])


def detect_concepts(query: str) -> list[str]:
    """Same matching rule as app/smart_search.py:detect_query_concepts.

    Whole-token match on the normalised query, first concept in dict order wins.
    Kept here so the taxonomy can be tested without importing the service.
    """
    q_norm = normalize_arabic(query)
    matched = []
    for key, concept in SEARCH_CONCEPTS.items():
        for term in concept["terms"]:
            t_norm = normalize_arabic(term)
            if t_norm and re.search(rf"(?:^|\s){re.escape(t_norm)}(?:\s|$)", q_norm):
                matched.append(key)
                break
    return matched


#: Queries a BIKIA buyer would actually type, used by the self-test below.
SAMPLE_QUERIES = [
    "عايز خردة نحاس في العاشر من رمضان",
    "سعر الحديد اليوم",
    "رمل مغسول نقلة",
    "طوب طفلي ألف طوبة",
    "بوية بلاستيك بستلة",
    "كانز ألومنيوم للبيع",
    "محتاج أسمنت بورتلاندي 50 طن",
    "سيراميك أرضيات كرتونة",
    "زلط سن 2",
    "بالتات خشب زان مستعملة",
    "براميل هاي دينستي",
    "أقمشة قطن رولات",
    "حديد مستعمل",
    "عندكم حاجة كويسة؟",
]


# ---------------------------------------------------------------------------
# Validation and export
# ---------------------------------------------------------------------------

#: Concepts that carry the category only on the parent side. This is how the current
#: service behaves (textiles matches only through parent_cats "others"), kept as-is
#: so the file is a faithful drop-in. Fixing it needs a backend category decision.
KNOWN_HOLES = {
    "textiles": "no exact_cats: a listing is matched only through parent_cats 'others' or by term in the text",
}


def validate() -> list[str]:
    problems = []
    for key, entry in MATERIALS.items():
        if not entry["terms"]:
            problems.append(f"{key}: no terms")
        if not entry["exact_cats"] and key not in KNOWN_HOLES:
            problems.append(f"{key}: no exact_cats (listing can never match by category)")
        if not entry.get("category") or not entry.get("category_key"):
            problems.append(f"{key}: missing category or category_key")
        if not entry.get("units"):
            problems.append(f"{key}: no units")
        if entry.get("vision_family") and entry["vision_family"] not in VISION_FAMILIES:
            problems.append(f"{key}: vision_family {entry['vision_family']!r} not in VISION_FAMILIES")
    for family in VISION_FAMILIES:
        if family not in VISION_FAMILY_TO_CONCEPT:
            problems.append(f"vision family {family!r} has no concept")

    seen = {}
    for key, concept in SEARCH_CONCEPTS.items():
        for term in concept["terms"]:
            norm = normalize_arabic(term)
            if norm in seen and seen[norm] != key:
                problems.append(f"term {term!r} appears in both {seen[norm]} and {key}")
            seen[norm] = key

    condition_terms = {
        normalize_arabic(t) for c in CONDITIONS.values() for t in c["terms"]
    }
    for key, concept in SEARCH_CONCEPTS.items():
        for term in concept["terms"]:
            if normalize_arabic(term) in condition_terms:
                problems.append(f"term {term!r} in {key} is also a condition word")
    return problems


def export_json(path: str | Path) -> Path:
    path = Path(path)
    payload = {
        "materials": {
            k: {**v, "exact_cats": sorted(v["exact_cats"]), "parent_cats": sorted(v["parent_cats"])}
            for k, v in MATERIALS.items()
        },
        "search_concepts": {
            k: {"terms": v["terms"], "exact_cats": sorted(v["exact_cats"]),
                "parent_cats": sorted(v["parent_cats"])}
            for k, v in SEARCH_CONCEPTS.items()
        },
        "category_by_concept": CATEGORY_BY_CONCEPT,
        "category_key_by_concept": CATEGORY_KEY_BY_CONCEPT,
        "vision_families": VISION_FAMILIES,
        "vision_family_to_concept": VISION_FAMILY_TO_CONCEPT,
        "vision_form_to_term": VISION_FORM_TO_TERM,
        "vision_rust_to_ar": VISION_RUST_TO_AR,
        "conditions": CONDITIONS,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _table() -> str:
    rows = ["concept | category | key | vision | kind | units | coverage"]
    for key in SEARCH_CONCEPTS:
        v = MATERIALS[key]
        coverage = "both" if v["vision_family"] else "text only"
        rows.append(
            f"{key} | {v['category']} | {v['category_key']} | {v['vision_family'] or '-'} | "
            f"{v['kind']} | {'، '.join(v['units'])} | {coverage}"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    problems = validate()
    print("materials:", len(MATERIALS), "| vision families:", len(VISION_FAMILIES),
          "| both:", len(CONCEPTS_WITH_VISION), "| text only:", len(CONCEPTS_TEXT_ONLY))
    print("validation:", "OK" if not problems else f"{len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    for key, why in KNOWN_HOLES.items():
        print(f"  known hole: {key}: {why}")
    print()
    print("self-test (same matching rule as smart_search.detect_query_concepts):")
    for query in SAMPLE_QUERIES:
        print(f"  {query!r:45} -> {detect_concepts(query) or 'no concept'}")
    print()
    print(_table())
    out = export_json(Path(__file__).with_name("materials_taxonomy.json"))
    print()
    print("wrote", out)
