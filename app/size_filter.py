"""Numeric sizes in a buyer's sentence, and whether a listing states the same size.

A buyer who writes "12 مم" means it as a filter. A listing that states a different size is
never an exact match; it can only come back as an alternative whose reason is "size". A
listing that states no size at all cannot be confirmed either, so it is treated the same
way. Mass units (طن, كجم, كيلو, جرام) are quantity, not size, and stay with the quantity
filters in smart_search.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional, Set

# Millimetres per unit.
SIZE_UNITS = {
    "ملليمتر": 1.0,
    "سنتيمتر": 10.0,
    "مللي": 1.0,
    "مم2": 1.0,
    "مم": 1.0,
    "سم": 10.0,
    "متر": 1000.0,
    "بوصة": 25.4,
    "بوصه": 25.4,
    "inch": 25.4,
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
}

# Specification keys that carry a length: diameter_mm, thickness_cm, length_m, and so on.
SPEC_KEY_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_UNIT_ALTERNATION = "|".join(sorted(SIZE_UNITS, key=len, reverse=True))
_SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(" + _UNIT_ALTERNATION + r")(?![\u0621-\u064Aa-zA-Z])",
    re.IGNORECASE,
)


def normalize_text(value: Any) -> str:
    """Digits, alef/ya/ta-marbuta and case folded, so units compare the same everywhere."""
    text = str(value or "").translate(_ARABIC_DIGITS)
    for source, target in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        text = text.replace(source, target)
    return re.sub(r"\s+", " ", text.lower()).strip()


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _millimetres(number: str, unit: str) -> Optional[float]:
    factor = SIZE_UNITS.get(normalize_text(unit))
    value = _to_float(number)
    if factor is None or value is None:
        return None
    return round(value * factor, 4)


def query_size(text: str) -> Optional[Dict[str, Any]]:
    """The first size the buyer states, in millimetres, or None when they state none."""
    match = _SIZE_RE.search(normalize_text(text))
    if not match:
        return None
    value = _millimetres(match.group(1), match.group(2))
    if value is None:
        return None
    return {"value_mm": value, "unit": match.group(2), "text": match.group(0).strip()}


def _spec_sizes(specs: Any) -> Set[float]:
    """Sizes carried by specification keys such as diameter_mm, where no unit follows the number."""
    sizes: Set[float] = set()
    if not isinstance(specs, Mapping):
        return sizes
    for key, value in specs.items():
        number = _to_float(value)
        if number is None:
            continue
        unit = normalize_text(key).rsplit("_", 1)[-1]
        factor = SPEC_KEY_UNITS.get(unit)
        if factor:
            sizes.add(round(number * factor, 4))
    return sizes


def listing_sizes(row: Mapping[str, Any]) -> Set[float]:
    """Every size the listing states, in millimetres."""
    specs = row.get("specifications")
    if specs is None:
        specs = row.get("specification")
    sizes: Set[float] = set(_spec_sizes(specs))
    text = " ".join(str(row.get(key) or "") for key in ("title", "description"))
    if isinstance(specs, Mapping):
        text = text + " " + " ".join(f"{key} {value}" for key, value in specs.items())
    elif specs:
        text = text + " " + str(specs)
    for match in _SIZE_RE.finditer(normalize_text(text)):
        value = _millimetres(match.group(1), match.group(2))
        if value is not None:
            sizes.add(value)
    return sizes


def size_allows(row: Mapping[str, Any], size: Optional[Mapping[str, Any]]) -> bool:
    """True when the listing states the size the buyer asked for."""
    if not size:
        return True
    wanted = size.get("value_mm")
    if wanted is None:
        return True
    return float(wanted) in listing_sizes(row)
