import json
import re
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import spacy

from .config import EMBEDDING_MODEL, INDEX_FILE, MODEL_DIR, UNKNOWN_SCORE_GAP, UNKNOWN_SEMANTIC_THRESHOLD
from .materials_taxonomy import CATEGORY_BY_CONCEPT as DEFAULT_CATEGORY_BY_CONCEPT
from .materials_taxonomy import CATEGORY_KEY_BY_CONCEPT as DEFAULT_CATEGORY_KEY_BY_CONCEPT
from .schemas import Listing
from .smart_search import (
    LEARNED_MATERIALS_PATH,
    MISSING_MATERIALS_PATH,
    filter_candidates,
    learn_material_concept,
    listing_matches_concepts,
    listing_to_passage,
    load_all_concepts,
    load_json_file,
    log_missing_material,
    normalize_arabic,
    understand_query,
)
from .size_filter import query_size, size_allows


INDEX_VERSION = 2


def _category_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or "").strip()
    return str(value or "").strip()


def _normalize_listing(value: Listing | Dict[str, Any]) -> Dict[str, Any]:
    item = value.model_dump() if isinstance(value, Listing) else dict(value)
    item["category"] = _category_name(item.get("category"))
    specs = item.get("specification") or item.get("specifications") or ""
    if isinstance(specs, dict):
        specs = " · ".join(f"{key}: {value}" for key, value in specs.items() if value is not None)
    item["specification"] = str(specs or "")
    return item


def _fingerprint(item: Dict[str, Any]) -> str:
    """Changes whenever the listing content changes, so a cached vector cannot go stale."""
    return json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)


class SearchEngine:
    def __init__(self) -> None:
        self.nlp = spacy.load(MODEL_DIR.as_posix())
        self.embedder = None
        self.records: Dict[str, Dict[str, Any]] = {}
        self._pending_listings: List[Dict[str, Any]] = []
        self._vector_cache: Dict[str, tuple] = {}
        self._load_index()

    def _load_index(self) -> None:
        if not INDEX_FILE.exists():
            return
        try:
            stored = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        version = stored.pop("_index_version", None)
        if version == INDEX_VERSION:
            self.records = stored
            return

        # Keep listing data from older index formats and rebuild its vectors lazily.
        for entry in stored.values():
            listing = entry.get("listing") if isinstance(entry, dict) else None
            if isinstance(listing, dict) and listing.get("id"):
                self._pending_listings.append(_normalize_listing(listing))

    def _save_index(self) -> None:
        INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"_index_version": INDEX_VERSION, **self.records}
        INDEX_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load_embedder(self):
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        return self.embedder

    def index_many(self, listings: Iterable[Listing | Dict[str, Any]]) -> int:
        merged: Dict[str, Dict[str, Any]] = {
            item["id"]: item for item in self._pending_listings if item.get("id")
        }
        for listing in listings:
            item = _normalize_listing(listing)
            if item.get("id"):
                merged[item["id"]] = item

        changed = [
            item for listing_id, item in merged.items()
            if listing_id not in self.records or self.records[listing_id].get("listing") != item
        ]
        if changed:
            passages = [
                "passage: " + normalize_arabic(listing_to_passage(item))
                for item in changed
            ]
            vectors = self._load_embedder().encode(
                passages,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for item, vector in zip(changed, vectors):
                self.records[item["id"]] = {
                    "listing": item,
                    "vector": np.asarray(vector, dtype=np.float32).tolist(),
                }
            self._pending_listings = []
            self._save_index()
        return len(merged)

    def index(self, listing: Listing | Dict[str, Any]) -> None:
        self.index_many([listing])

    def delete(self, listing_id: str) -> bool:
        existed = self.records.pop(listing_id, None) is not None
        before = len(self._pending_listings)
        self._pending_listings = [item for item in self._pending_listings if item.get("id") != listing_id]
        existed = existed or len(self._pending_listings) != before
        if existed:
            self._save_index()
        return existed

    def _request_records(self, listings: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
        """Vectors for exactly the listings in this request.

        /ai/search is request-scoped: the caller's own listings are the only candidates, so the
        shared store is never consulted and an id from an earlier request cannot come back.
        Vectors are cached per listing id and content, so a repeated request embeds nothing.
        """
        items: List[Dict[str, Any]] = []
        seen = set()
        for listing in listings:
            item = _normalize_listing(listing)
            if item.get("id") and item["id"] not in seen:
                seen.add(item["id"])
                items.append(item)
        if not items:
            return {}
        if len(self._vector_cache) > 5000:
            self._vector_cache.clear()
        stale = [
            item for item in items
            if item["id"] not in self._vector_cache
            or self._vector_cache[item["id"]][0] != _fingerprint(item)
        ]
        if stale:
            passages = ["passage: " + normalize_arabic(listing_to_passage(item)) for item in stale]
            vectors = self._load_embedder().encode(
                passages,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for item, vector in zip(stale, vectors):
                self._vector_cache[item["id"]] = (
                    _fingerprint(item),
                    np.asarray(vector, dtype=np.float32),
                )
        return {
            item["id"]: {"listing": item, "vector": self._vector_cache[item["id"]][1]}
            for item in items
        }

    @staticmethod
    def _location_text(item: Dict[str, Any]) -> str:
        return normalize_arabic(" ".join(str(item.get(key) or "") for key in ("city", "governorate")))

    @staticmethod
    def _price(item: Dict[str, Any]) -> Optional[float]:
        try:
            return float(item.get("price")) if item.get("price") is not None else None
        except (TypeError, ValueError):
            return None

    def _rank(
        self,
        listings: List[Dict[str, Any]],
        indices: List[int],
        parsed: Dict[str, Any],
        similarities: np.ndarray,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        query_tokens = [
            token for token in normalize_arabic(parsed["semantic_query"]).split()
            if len(token) >= 2
        ]
        concepts = parsed["concepts"]
        scored = []
        for index in indices:
            item = listings[index]
            similarity = float(similarities[index])
            blob = normalize_arabic(listing_to_passage(item))
            if concepts:
                concept_hit = any(
                    any(normalize_arabic(term) in blob for term in parsed["concept_terms"].get(concept, []))
                    for concept in concepts
                )
                lexical = 1.0 if concept_hit else 0.0
            else:
                hits = sum(1 for token in query_tokens if token in blob)
                lexical = hits / len(query_tokens) if query_tokens else 0.0

            score = similarity + (0.15 * lexical) + (0.10 if concepts else 0.0)
            scored.append((score, similarity, lexical, item))

        scored.sort(key=lambda row: row[0], reverse=True)
        if scored and not concepts:
            best_score = scored[0][0]
            scored = [
                row for row in scored
                if best_score - row[0] <= UNKNOWN_SCORE_GAP
                and (row[2] > 0 or row[1] >= UNKNOWN_SEMANTIC_THRESHOLD)
            ]

        results = []
        for score, similarity, lexical, item in scored[:top_k]:
            results.append({
                "listing_id": item["id"],
                "id": item["id"],
                "title": item.get("title"),
                "description": item.get("description"),
                "category": _category_name(item.get("category")),
                "condition": item.get("condition"),
                "price": item.get("price"),
                "availableQuantity": item.get("availableQuantity"),
                "unit": item.get("unit"),
                "city": item.get("city"),
                "governorate": item.get("governorate"),
                "score": round(score, 6),
                "similarity": round(similarity, 6),
                "lexical_score": round(lexical, 4),
            })
        return results

    def _run_pipeline(
        self,
        parsed: Dict[str, Any],
        top_k: int,
        records: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        records = self.records if records is None else records
        listings = [entry["listing"] for entry in records.values()]
        if not listings:
            return [], [], None

        query_vector = self._load_embedder().encode(
            "query: " + normalize_arabic(parsed["embed_query"]),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray([entry["vector"] for entry in records.values()], dtype=np.float32)
        similarities = vectors @ np.asarray(query_vector, dtype=np.float32)

        material_pool = [
            index for index, item in enumerate(listings)
            if listing_matches_concepts(item, parsed["concepts"], parsed["all_concepts"])
        ]
        exact_indices = filter_candidates(listings, material_pool, parsed)

        size = parsed.get("size")
        size_dropped: List[int] = []
        if size:
            kept: List[int] = []
            for index in exact_indices:
                if size_allows(listings[index], size):
                    kept.append(index)
                else:
                    size_dropped.append(index)
            exact_indices = kept

        exact = self._rank(listings, exact_indices, parsed, similarities, top_k)

        alternatives: List[Dict[str, Any]] = []
        alt_reason = None
        if size_dropped:
            # A size the buyer stated is a hard filter. A listing that states a different size,
            # or states none at all, is never exact; it comes back as an alternative.
            alternatives = self._rank(listings, size_dropped, parsed, similarities, top_k)
            alt_reason = "size"
        elif not exact and material_pool:
            steps = []
            if parsed["condition"]:
                steps.append((True, False, True, "مفيش نفس الحالة المطلوبة — دي نفس المادة بالحالة المتاحة."))
            if parsed["location_terms"]:
                steps.append((False, True, True, "مفيش نفس المادة في المكان المطلوب — دي نفس المادة في أماكن أخرى."))
            if parsed["min_price"] is not None or parsed["max_price"] is not None:
                steps.append((True, True, False, "مفيش نفس المادة بالسعر المطلوب — دي نفس المادة بسعر آخر."))
            steps.append((False, False, False, "مفيش تطابق كامل — دي نفس المادة بشروط مختلفة."))

            seen = set()
            for use_location, use_condition, use_price, reason in steps:
                indices = filter_candidates(
                    listings,
                    material_pool,
                    parsed,
                    use_loc=use_location,
                    use_cond=use_condition,
                    use_price=use_price,
                )
                if indices:
                    ranked = self._rank(listings, indices, parsed, similarities, top_k)
                    ranked = [item for item in ranked if item["listing_id"] not in seen]
                    if ranked:
                        alternatives = ranked
                        alt_reason = reason
                        break
                    seen.update(item["listing_id"] for item in ranked)
        return exact, alternatives, alt_reason

    def search(
        self,
        query: str,
        top_k: int,
        parsed_override: Optional[Dict[str, Any]] = None,
        listings: Optional[Iterable[Any]] = None,
        remember: bool = False,
    ) -> Dict[str, Any]:
        # Request-scoped when the caller sends its own listings; the shared store is only for
        # callers that index separately through /ai/index-listing.
        records = self._request_records(listings) if listings is not None else None
        if remember and records:
            # /ai/image-search carries no listings of its own, so the store stays warm from here.
            # It is written, never read, by /ai/search. Vectors go in as plain lists, the same
            # shape index_many writes, so the index file can still be saved by /ai/index-listing
            # and by the delete route.
            self.records.update({
                listing_id: {
                    "listing": entry["listing"],
                    "vector": np.asarray(entry["vector"], dtype=np.float32).tolist(),
                }
                for listing_id, entry in records.items()
            })
            if len(self.records) > 5000:
                self.records.clear()
        if records is None and self._pending_listings:
            self.index_many([])

        concepts = load_all_concepts()
        parsed = (
            parsed_override
            if parsed_override is not None
            else understand_query(query, self.nlp, concepts)
        )
        parsed["concept_terms"] = {key: value["terms"] for key, value in concepts.items()}
        parsed["all_concepts"] = concepts
        parsed["size"] = query_size(query)
        exact, alternatives, alt_reason = self._run_pipeline(parsed, top_k, records)

        api_status = "not_needed"
        api_error = None
        category_guess = DEFAULT_CATEGORY_BY_CONCEPT.get(parsed["concepts"][0]) if parsed["concepts"] else None
        category_key = DEFAULT_CATEGORY_KEY_BY_CONCEPT.get(parsed["concepts"][0]) if parsed["concepts"] else None
        learned = False
        if not parsed["concepts"] and not exact and not alternatives:
            api_status = "escalated_no_key"
            try:
                from .smart_search import call_external_llm_api

                external = call_external_llm_api(query)
                if external:
                    api_status = "resolved_via_api"
                    material_ar = str(external.get("material_ar") or parsed["semantic_query"]).strip()
                    material_en = str(external.get("material_en") or "").strip()
                    synonyms = external.get("synonyms") if isinstance(external.get("synonyms"), list) else []
                    category_guess = external.get("category_guess")
                    if category_guess:
                        category_key = str(category_guess).strip().lower()
                    slug = learn_material_concept(material_ar, material_en, synonyms, category_guess)
                    learned = True

                    concepts = load_all_concepts()
                    parsed["concepts"] = [slug]
                    parsed["concept_terms"] = {key: value["terms"] for key, value in concepts.items()}
                    parsed["all_concepts"] = concepts
                    parsed["semantic_query"] = " ".join([material_ar, *synonyms]).strip() or parsed["semantic_query"]
                    parsed["embed_query"] = " ".join(dict.fromkeys([material_ar, material_en, *synonyms])).strip()
                    parsed["source"] = "external_api -> learned_locally"
                    if external.get("condition") and not parsed.get("condition"):
                        parsed["condition"] = external["condition"]
                    if external.get("location") and not parsed.get("location_terms"):
                        parsed["location_terms"] = [normalize_arabic(str(external["location"]))]
                    if external.get("min_price") is not None and parsed.get("min_price") is None:
                        parsed["min_price"] = float(external["min_price"])
                    if external.get("max_price") is not None and parsed.get("max_price") is None:
                        parsed["max_price"] = float(external["max_price"])
                    exact, alternatives, alt_reason = self._run_pipeline(parsed, top_k, records)
            except Exception as exc:  # External parsing must never take down marketplace search.
                api_status = "api_error"
                api_error = str(exc)

        missing = None
        if not exact:
            # A demand can be routed to sellers only when local rules or a
            # mapped provider category identified a catalog category. The AI
            # service has no buyer identity or opt-in state, so consumers of
            # this payload must still ask the buyer before creating alerts.
            category_resolved = bool(category_guess)
            missing = {
                "should_notify_sellers": category_resolved,
                "should_offer_buyer_alert": category_resolved,
                "alert_eligible": category_resolved,
                "buyer_opt_in_required": True,
                "requires_category_confirmation": not category_resolved,
                "material_key": parsed["concepts"][0] if parsed["concepts"] else None,
                "material_label": parsed["semantic_query"],
                "category_guess": category_guess,
                "category_key": category_key,
                "condition": parsed.get("condition"),
                "location": parsed.get("location_terms") or None,
                "min_price": parsed.get("min_price"),
                "max_price": parsed.get("max_price"),
                "raw_query": query,
            }
            if not parsed["concepts"] and not alternatives:
                missing = log_missing_material(
                    parsed["semantic_query"],
                    query,
                    category_guess=category_guess,
                    api_used=api_status == "resolved_via_api",
                ) | missing

        if not (self.records if records is None else records):
            status = "NO_INDEX"
        else:
            status = "MATCH_FOUND" if exact else "NO_EXACT_MATCH"

        public_parsed = {key: value for key, value in parsed.items() if key not in {"concept_terms", "all_concepts"}}

        return {
            "status": status,
            "query": query,
            "parsed": public_parsed,
            "exact_listing_ids": [item["listing_id"] for item in exact],
            "alternative_listing_ids": [item["listing_id"] for item in alternatives],
            "results": exact,
            "alternatives": alternatives,
            "alt_reason": alt_reason,
            "missing_demand": missing,
            "resolved_by": (
                "external_api -> learned_locally"
                if parsed.get("source", "").startswith("external_api")
                else "local_ner+rules+hybrid_search"
            ),
            "api_status": api_status,
            "api_error": api_error,
            "learned": learned,
            "learned_count": len(load_json_file(LEARNED_MATERIALS_PATH, {})),
            "missing_count": len(load_json_file(MISSING_MATERIALS_PATH, {})),
        }

    @staticmethod
    def missing_materials() -> List[Dict[str, Any]]:
        return list(load_json_file(MISSING_MATERIALS_PATH, {}).values())
