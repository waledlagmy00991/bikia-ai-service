from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Listing(BaseModel):
    id: str
    title: str = ""
    description: str = ""
    category: Optional[Any] = None
    condition: Optional[str] = None
    city: Optional[str] = None
    governorate: Optional[str] = None
    specifications: Optional[Any] = None
    price: Optional[float] = None
    availableQuantity: Optional[float] = None
    unit: Optional[str] = None
    status: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=20, ge=1, le=100)
    listings: Optional[List[Listing]] = None


class IndexRequest(BaseModel):
    listing: Listing


class SearchResponse(BaseModel):
    status: str
    query: str
    parsed: Dict[str, Any]
    exact_listing_ids: List[str]
    alternative_listing_ids: List[str] = []
    results: List[Dict[str, Any]] = []
    alternatives: List[Dict[str, Any]] = []
    alt_reason: Optional[str] = None
    missing_demand: Optional[Dict[str, Any]] = None
    resolved_by: str
    api_status: Optional[str] = None
    api_error: Optional[str] = None
    learned: bool = False
    learned_count: int = 0
    missing_count: int = 0
