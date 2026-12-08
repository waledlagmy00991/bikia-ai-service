import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import b2b_domain_lexicon as lex
from .config import DATA_DIR

LEARNED_MATERIALS_PATH = DATA_DIR / "learned_materials.json"
MISSING_MATERIALS_PATH = DATA_DIR / "missing_materials.json"

CONDITION_MAP = {
    "سكراب": "scrap", "خردة": "scrap", "خرده": "scrap", "كسر": "scrap", "هالك": "scrap",
    "بواقي": "scrap", "فضلات": "scrap", "نشارة": "scrap", "رايش": "scrap", "مقصوص": "scrap", "scrap": "scrap",
    "مستعمل": "used", "مستعمله": "used", "مستعملة": "used", "قديم": "used", "قديمة": "used",
    "استعمال": "used", "كسر زيرو": "used", "used": "used",
    "جديد": "new", "جديدة": "new", "زيرو": "new", "new": "new",
}

CONDITION_AR = {
    "scrap": "خردة سكراب كسر هالك",
    "used": "مستعمل قديم استعمال",
    "new": "جديد زيرو",
}

BASE_MATERIAL_CONCEPTS = {
    "iron_steel": {
        "terms": ["حديد", "صلب", "تسليح", "صاج", "ستيل", "زهر", "اسياخ", "steel", "iron", "rebar"],
        "exact_cats": {"steel"},
        "parent_cats": {"metals"},
    },
    "copper": {
        "terms": ["نحاس", "نحاسي", "copper", "brass", "bronze"],
        "exact_cats": {"copper"},
        "parent_cats": {"metals"},
    },
    "aluminum": {
        "terms": ["الومنيوم", "الومونيوم", "المونيوم", "المونيا", "كانز", "aluminum", "aluminium"],
        "exact_cats": {"aluminum"},
        "parent_cats": {"metals"},
    },
    "metals_general": {
        "terms": ["معادن", "معدن", "فلز", "فلزات", "metals", "metal"],
        "exact_cats": {"metals", "steel", "copper", "aluminum"},
        "parent_cats": set(),
    },
    "hdpe": {
        "terms": ["براميل", "جراكن", "هاي دينستي", "hdpe", "pe100", "pe80"],
        "exact_cats": {"hdpe"},
        "parent_cats": {"plastics"},
    },
    "pet": {
        "terms": ["ازايز", "قوارير", "زجاجات", "pet"],
        "exact_cats": {"pet"},
        "parent_cats": {"plastics"},
    },
    "plastics_general": {
        "terms": ["بلاستيك", "بوليمر", "حبيبات", "خرز", "نايلون", "بولي", "plastic", "plastics", "polymer", "pvc", "pp", "ldpe"],
        "exact_cats": {"plastics", "hdpe", "pet"},
        "parent_cats": set(),
    },
    "wood": {
        "terms": ["خشب", "اخشاب", "طبليات", "بالتات", "زان", "تيك", "موسكي", "ابلكاش", "wood", "timber", "teak", "pallet", "pallets", "mdf"],
        "exact_cats": {"wood"},
        "parent_cats": set(),
    },
    "glass": {
        "terms": ["زجاج", "قزاز", "بلور", "glass"],
        "exact_cats": {"glass"},
        "parent_cats": set(),
    },
    "paper": {
        "terms": ["ورق", "كرتون", "كراتين", "دشت", "paper", "cardboard", "pulp"],
        "exact_cats": {"paper & cardboard"},
        "parent_cats": set(),
    },
    "leather": {
        "terms": ["جلد", "جلود", "leather", "hides"],
        "exact_cats": {"leather"},
        "parent_cats": set(),
    },
    "machinery": {
        "terms": ["معدات", "ماكينات", "ماكينة", "ماكينه", "مكن", "غيار", "cnc", "machinery", "equipment", "machine", "machines", "spare"],
        "exact_cats": {"industrial equipment"},
        "parent_cats": set(),
    },
    "textiles": {
        "terms": ["قماش", "اقمشة", "اقمشه", "نسيج", "غزل", "قطن", "ملابس", "رولات", "textile", "textiles", "fabric", "cotton"],
        "exact_cats": set(),
        "parent_cats": {"others"},
    },
}

CATEGORY_ENRICHMENT = {
    "metals": "معادن فلزات metals",
    "copper": "نحاس سلك نحاس copper",
    "aluminum": "الومنيوم الومونيوم كانز aluminum",
    "steel": "حديد صلب تسليح صاج ستيل steel iron",
    "plastics": "بلاستيك بوليمر حبيبات خرز plastics",
    "hdpe": "بلاستيك بولي ايثيلين براميل جراكن هاي دينستي hdpe",
    "pet": "بلاستيك ازايز قوارير زجاجات مياه pet",
    "glass": "زجاج قزاز لوح زجاج glass",
    "paper & cardboard": "ورق كرتون دشت كراتين paper cardboard",
    "wood": "خشب اخشاب طبليات بالتات زان تيك wood timber",
    "leather": "جلد جلود قصاقيص جلد leather",
    "industrial equipment": "معدات صناعية ماكينات قطع غيار مكن industrial equipment machinery cnc",
    "others": "اخرى قماش نسيج غزل رولات منسوجات textile fabric others",
}

CITY_SYNONYMS = [
    ["10th of ramadan", "العاشر من رمضان", "العاشر"],
    ["borg el arab", "برج العرب"],
    ["alexandria", "الإسكندرية", "اسكندرية", "alex", "montazah", "falaky"],
    ["assiut", "أسيوط", "اسيوط"],
    ["cairo", "القاهرة"],
    ["giza", "الجيزة"],
    ["mansoura", "المنصورة"],
    ["suez", "السويس"],
    ["6th of october", "السادس من اكتوبر", "6 اكتوبر", "اكتوبر"],
    ["sadat", "مدينة السادات", "السادات"],
    ["mahalla", "المحلة الكبرى", "المحلة"],
    ["damietta", "دمياط"],
]

CITY_BILINGUAL = {group[0]: " ".join(group[1:]) for group in CITY_SYNONYMS}

ARABIC_NUM_WORDS = {
    "الف": 1000, "ألف": 1000, "الاف": 1000, "آلاف": 1000,
    "مليون": 1_000_000, "ميه": 100, "مئة": 100, "مائة": 100,
}

PHYSICAL_UNITS = {
    "طن", "كيلو", "كجم", "كيلوجرام", "جرام", "جم", "متر", "سم",
    "قطعة", "قطعه", "حبة", "حبه", "برميل", "شكارة", "شكاره", "لتر",
    "بالة", "باله", "ربطة", "ربطه", "طبلية", "طبليه", "لوح",
    "kg", "g", "ton", "tons", "piece", "pieces", "m", "m3", "liter",
}

INTENT_STOPWORDS = {
    "عاوز", "عايز", "محتاج", "بدور", "ابحث", "اريد", "ممكن", "لو", "سمحت",
    "عندي", "احتياج", "عندكم", "في", "من", "على", "علي", "عن", "الي", "إلى",
    "ل", "ب", "بسعر", "سعر", "بحد", "اقصى", "اقل", "تحت", "فوق", "اكتر", "اكثر",
    "حدود", "حوالي", "او", "أو", "و", "لـ", "بـ", "جنيه", "ج", "egp", "مصر",
}


def normalize_arabic(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[أإآ]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    return text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))


def load_json_file(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json_file(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_all_concepts() -> dict:
    concepts = {k: {"terms": list(v["terms"]), "exact_cats": set(v["exact_cats"]), "parent_cats": set(v["parent_cats"]), "learned": False} for k, v in BASE_MATERIAL_CONCEPTS.items()}
    learned = load_json_file(LEARNED_MATERIALS_PATH, {})
    for cname, entry in learned.items():
        concepts[cname] = {
            "terms": list(dict.fromkeys(entry.get("terms", []))),
            "exact_cats": set(entry.get("exact_cats", [])),
            "parent_cats": set(entry.get("parent_cats", [])),
            "learned": True,
        }
    return concepts


def build_loc_aliases():
    loc_aliases = {}
    for group in CITY_SYNONYMS:
        norm_group = [normalize_arabic(g) for g in group]
        for g in norm_group:
            loc_aliases[g] = norm_group
    for hub in lex.EGYPTIAN_HUBS:
        h_name = normalize_arabic(hub["name"])
        if h_name not in loc_aliases:
            loc_aliases[h_name] = [h_name, normalize_arabic(hub["governorate"])]
    return loc_aliases


LOC_ALIASES = build_loc_aliases()


def parse_num_multiplier(num_str: str, mult_word: str | None = None) -> float:
    val = float(num_str)
    if mult_word:
        val *= ARABIC_NUM_WORDS.get(normalize_arabic(mult_word), 1)
    return val


def extract_numbers_disambiguated(query: str, entities: list[tuple[str, str, int, int]]):
    q_norm = normalize_arabic(query)
    min_price, max_price, min_qty = None, None, None
    consumed_spans = []

    max_cues = r"(?:اقل من|تحت|بحد اقصي|لا يتعدي|ميتعداش|لحد|under|below|max)"
    min_cues = r"(?:فوق|اكتر من|اكثر من|علي الاقل|بدايه من|من اول|above|min)"
    target_cues = r"(?:بسعر|بـ|ب|في حدود|حوالي|تقريبا)"

    for pattern, kind in [
        (rf"({max_cues})\s+(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?(?:\s*(جنيه|ج|egp))?", "max"),
        (rf"({min_cues})\s+(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?(?:\s*(جنيه|ج|egp))?", "min"),
        (rf"(?:^|\s)({target_cues})\s*(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?(?:\s*(جنيه|ج|egp))?(?=\s|$)", "target"),
        (rf"(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?\s*(جنيه|ج|egp)", "target"),
    ]:
        for m in re.finditer(pattern, q_norm):
            groups = m.groups()
            if kind == "target" and len(groups) == 3 and groups[0][0].isdigit():
                val = parse_num_multiplier(groups[0], groups[1])
            else:
                val = parse_num_multiplier(groups[1], groups[2])
            if kind == "min":
                min_price = val
            else:
                max_price = val
            consumed_spans.append((m.start(), m.end()))

    if min_price is None and max_price is None:
        for text_val, label, s, e in entities:
            if label != "PRICE":
                continue
            m = re.search(r"(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?", normalize_arabic(text_val))
            if m:
                max_price = parse_num_multiplier(m.group(1), m.group(2))
                consumed_spans.append((s, e))

    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([^\s\d]+)", q_norm):
        unit_tok = m.group(2)
        if unit_tok in PHYSICAL_UNITS:
            if not any(s <= m.start() < e for s, e in consumed_spans):
                min_qty = float(m.group(1))
                consumed_spans.append((m.start(), m.end()))

    return min_price, max_price, min_qty




def listing_to_passage(item: dict) -> str:
    category = item.get("category") or ""
    cat = str(category.get("name") if isinstance(category, dict) else category).strip()
    cat_extra = CATEGORY_ENRICHMENT.get(cat.lower(), cat)
    cond = str(item.get("condition") or "").lower()
    cond_extra = CONDITION_AR.get(cond, cond)
    city = str(item.get("city") or "").strip()
    city_extra = CITY_BILINGUAL.get(city.lower(), "")
    specs = item.get("specification") or item.get("specifications") or ""
    if isinstance(specs, dict):
        specs = " · ".join(f"{key}: {value}" for key, value in specs.items() if value is not None)
    parts = [
        item.get("title", ""),
        f"Category: {cat} ({cat_extra})" if cat else "",
        f"Condition: {cond} ({cond_extra})" if cond else "",
        f"Description: {item.get('description', '')}",
        f"Specs: {specs}" if specs else "",
        f"Location: {city} {city_extra}, {item.get('governorate', '')}",
    ]
    return " | ".join(p for p in parts if p)


def detect_query_concepts(semantic_query: str, concepts_dict: dict) -> list[str]:
    q_norm = normalize_arabic(semantic_query)
    matched = []
    for cname, spec in concepts_dict.items():
        for term in spec["terms"]:
            t_norm = normalize_arabic(term)
            if t_norm and re.search(rf"(?:^|\s){re.escape(t_norm)}(?:\s|$)", q_norm):
                matched.append(cname)
                break
    return matched


def listing_matches_concepts(item: dict, concepts: list[str], concepts_dict: dict) -> bool:
    if not concepts:
        return True
    category = item.get("category") or ""
    cat_name = normalize_arabic(category.get("name") if isinstance(category, dict) else category or "")
    own_text = normalize_arabic(
        f"{item.get('title', '')} {item.get('description', '')} {item.get('specification', '')}"
    )
    for cname in concepts:
        spec = concepts_dict.get(cname)
        if not spec:
            continue
        if cat_name in spec["exact_cats"]:
            return True
        if any(re.search(rf"(?:^|\s){re.escape(normalize_arabic(t))}(?:\s|$)", own_text) for t in spec["terms"]):
            return True
    return False


def understand_query(query: str, nlp, concepts_dict: dict) -> dict:
    doc = nlp(query)
    entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]

    materials, specs, locations, conditions = [], [], [], []
    for text_val, label, _s, _e in entities:
        if label == "MATERIAL":
            materials.append(text_val)
        elif label == "SPECIFICATION":
            specs.append(text_val)
        elif label == "LOCATION":
            locations.append(text_val)
        elif label == "CONDITION":
            conditions.append(text_val)

    min_price, max_price, min_qty = extract_numbers_disambiguated(query, entities)

    mapped_condition = None
    for c in conditions + [query]:
        c_norm = normalize_arabic(c)
        for k, v in CONDITION_MAP.items():
            if re.search(rf"(?:^|\s){re.escape(normalize_arabic(k))}(?:\s|$)", c_norm):
                mapped_condition = v
                break
        if mapped_condition:
            break

    location_terms = []
    for loc in locations:
        loc_norm = normalize_arabic(loc)
        matched = None
        for k, aliases in LOC_ALIASES.items():
            if k == loc_norm or k in loc_norm or loc_norm in k:
                matched = aliases
                break
        location_terms.extend(matched if matched else [loc_norm])

    if not location_terms:
        q_norm = normalize_arabic(query)
        for k in sorted(LOC_ALIASES.keys(), key=len, reverse=True):
            if re.search(rf"(?:^|\s){re.escape(k)}(?:\s|$)", q_norm):
                location_terms.extend(LOC_ALIASES[k])
                break
    location_terms = list(dict.fromkeys(location_terms))

    semantic_parts = materials + specs + conditions
    raw_sem = " ".join(semantic_parts) if semantic_parts else query

    q_clean = normalize_arabic(raw_sem)
    for loc in locations + location_terms:
        loc_n = normalize_arabic(loc)
        if len(loc_n) >= 2:
            q_clean = re.sub(rf"(?:^|\s){re.escape(loc_n)}(?=\s|$)", " ", q_clean)
    q_clean = re.sub(r"\d+(?:\.\d+)?", " ", q_clean)
    tokens = [
        t for t in q_clean.split()
        if t not in INTENT_STOPWORDS and t not in ARABIC_NUM_WORDS and t not in PHYSICAL_UNITS
    ]
    semantic_query = " ".join(dict.fromkeys(tokens)).strip() or query.strip()

    concepts = detect_query_concepts(semantic_query, concepts_dict)

    expanded_terms = [semantic_query]
    for cname in concepts:
        for t in concepts_dict[cname]["terms"][:5]:
            if t.isascii():
                expanded_terms.append(t)
    embed_query = " ".join(dict.fromkeys(expanded_terms))

    return {
        "entities": [{"text": t, "label": l} for t, l, _, _ in entities],
        "semantic_query": semantic_query,
        "embed_query": embed_query,
        "concepts": concepts,
        "condition": mapped_condition,
        "location_terms": location_terms,
        "min_price": min_price,
        "max_price": max_price,
        "min_qty": min_qty,
        "source": "local_ner",
    }


def call_external_llm_api(query: str, provider_override: str = "", api_key_override: str = "") -> dict | None:
    """
    External AI API Fallback:
    Called ONLY when local NER + lexicon cannot identify the material/intent and local search finds nothing.
    Returns structured JSON matching our local parser schema.
    Supports: Gemini API (GEMINI_API_KEY) or OpenAI-compatible API (OPENAI_API_KEY / GROQ_API_KEY).
    """
    gemini_key = (api_key_override if provider_override == "gemini" else "") or os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = (api_key_override if provider_override in ("openai", "groq") else "") or os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("GROQ_API_KEY", "").strip()

    if provider_override == "gemini" and api_key_override:
        gemini_key = api_key_override
    elif provider_override in ("openai", "groq") and api_key_override:
        openai_key = api_key_override

    system_prompt = (
        "You are an Egyptian B2B industrial surplus search parser. "
        "Extract the user's intent into strict JSON ONLY with keys: "
        '{"material_ar": string, "material_en": string, "synonyms": [string], '
        '"category_guess": one of ["Metals","Copper","Aluminum","Steel","Plastics","HDPE","PET","Glass","Paper & Cardboard","Wood","Leather","Industrial Equipment","Others"], '
        '"condition": "new"|"used"|"scrap"|null, "location": string|null, "min_price": number|null, "max_price": number|null}. '
        "Return valid JSON only, no markdown."
    )

    if gemini_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={urllib.parse.quote(gemini_key)}"
        body = {
            "contents": [{"parts": [{"text": f"{system_prompt}\n\nUser query: {query}"}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(raw_text)

    if openai_key:
        base_url = "https://api.groq.com/openai/v1/chat/completions" if (provider_override == "groq" or os.environ.get("GROQ_API_KEY")) else "https://api.openai.com/v1/chat/completions"
        model_name = "llama-3.1-8b-instant" if "groq" in base_url else "gpt-4o-mini"
        body = {
            "model": model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
        }
        req = urllib.request.Request(
            base_url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_text = payload["choices"][0]["message"]["content"]
        return json.loads(raw_text)

    return None


def log_missing_material(material_name: str, query: str, category_guess: str | None = None, api_used: bool = False):
    data = load_json_file(MISSING_MATERIALS_PATH, {})
    key = normalize_arabic(material_name) or normalize_arabic(query)
    entry = data.get(key, {
        "material": material_name or query,
        "category_guess": category_guess,
        "count": 0,
        "api_resolved": api_used,
        "sample_queries": [],
        "first_seen": datetime.now(timezone.utc).isoformat(),
        "last_seen": None,
    })
    entry["count"] += 1
    if category_guess and not entry.get("category_guess"):
        entry["category_guess"] = category_guess
    if api_used:
        entry["api_resolved"] = True
    if query not in entry["sample_queries"]:
        entry["sample_queries"] = (entry["sample_queries"] + [query])[-5:]
    entry["last_seen"] = datetime.now(timezone.utc).isoformat()
    data[key] = entry
    save_json_file(MISSING_MATERIALS_PATH, data)
    return entry


def learn_material_concept(material_ar: str, material_en: str, synonyms: list[str], category_guess: str | None):
    data = load_json_file(LEARNED_MATERIALS_PATH, {})
    slug = re.sub(r"[^a-z0-9_]+", "_", (material_en or material_ar).lower()).strip("_") or f"learned_{hashlib.sha1(material_ar.encode('utf-8')).hexdigest()[:10]}"
    terms = [t for t in [material_ar, material_en, *(synonyms or [])] if t and str(t).strip()]
    cat_lower = str(category_guess or "").strip().lower()
    # Map broad categories vs exact leaf categories safely:
    leaf_cats = {"copper", "aluminum", "steel", "hdpe", "pet", "glass", "paper & cardboard", "wood", "leather", "industrial equipment"}
    exact_cats = [cat_lower] if cat_lower in leaf_cats else []
    data[slug] = {
        "terms": list(dict.fromkeys(terms)),
        "exact_cats": exact_cats,
        "parent_cats": [cat_lower] if cat_lower and cat_lower not in leaf_cats else [],
        "learned_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json_file(LEARNED_MATERIALS_PATH, data)
    return slug


def filter_candidates(listings: list[dict], indices: list[int], parsed: dict, use_loc=True, use_cond=True, use_price=True):
    out = []
    for i in indices:
        item = listings[i]
        price = float(item.get("price") or 0)
        if use_price:
            if parsed["min_price"] is not None and price < parsed["min_price"]:
                continue
            if parsed["max_price"] is not None and price > parsed["max_price"]:
                continue
        if use_cond and parsed["condition"] and str(item.get("condition", "")).lower() != parsed["condition"]:
            continue
        if parsed.get("min_qty") is not None:
            try:
                available = float(item.get("availableQuantity") or item.get("quantity") or 0)
            except (TypeError, ValueError):
                available = 0
            if available < parsed["min_qty"]:
                continue
        if use_loc and parsed["location_terms"]:
            loc_blob = normalize_arabic(f"{item.get('city', '')} {item.get('governorate', '')}")
            if not any(normalize_arabic(term) in loc_blob for term in parsed["location_terms"]):
                continue
        out.append(i)
    return out


