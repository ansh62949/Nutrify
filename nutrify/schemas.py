"""Nutrify Data Transfer Objects and Schemas.

Defines Pydantic models for multimodal meal analysis, segmentation masks,
bounding boxes, uncertainty bounds, deterministic nutrition, provenance,
and interactive user corrections.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Normalized [ymin, xmin, ymax, xmax] or absolute coordinates."""
    ymin: float = Field(ge=0)
    xmin: float = Field(ge=0)
    ymax: float = Field(ge=0)
    xmax: float = Field(ge=0)
    format: Literal["normalized_0_1", "pixel"] = "normalized_0_1"


class BoundingMask(BaseModel):
    """A serializable segmentation mask representation."""
    mask_id: Optional[str] = None
    rle: Optional[Dict[str, Any]] = None
    polygon: Optional[List[List[float]]] = None  # [[x1, y1], [x2, y2], ...]
    width: Optional[int] = Field(default=None, ge=1)
    height: Optional[int] = Field(default=None, ge=1)
    area_pixels: Optional[int] = None
    area_percentage: Optional[float] = Field(default=None, ge=0, le=100)
    bounding_box: Optional[BoundingBox] = None
    model_name: Optional[str] = None
    model_checkpoint: Optional[str] = None
    prompt_type: Optional[str] = None  # "box", "point", "automatic", "multimodal"
    confidence_score: Optional[float] = None  # e.g. SAM 2 predicted IoU score
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RecognitionCandidate(BaseModel):
    """Raw candidate returned by a Vision-Language or segmentation adapter."""
    canonical_id: str
    name: str
    hindi_name: Optional[str] = None
    confidence: float = Field(ge=0, le=1)
    category: Optional[str] = None
    mask: Optional[BoundingMask] = None
    bounding_box: Optional[BoundingBox] = None
    estimated_grams: Optional[float] = Field(default=None, gt=0)
    quantity_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    portion_source: Optional[Literal["model_predicted", "heuristic_geometry", "user_confirmed"]] = None
    cooking_method: Optional[str] = None
    likely_ingredients: List[str] = Field(default_factory=list)


class NutritionValues(BaseModel):
    """Deterministic macronutrient quantities in grams / kcal."""
    calories_kcal: float = Field(ge=0)
    protein_g: float = Field(ge=0)
    carbohydrates_g: float = Field(ge=0)
    fat_g: float = Field(ge=0)
    fiber_g: float = Field(ge=0)


class NutritionUncertainty(BaseModel):
    """Macronutrient uncertainty intervals (confidence bounds)."""
    calories_min: float = Field(ge=0)
    calories_max: float = Field(ge=0)
    protein_min: float = Field(ge=0)
    protein_max: float = Field(ge=0)
    carbohydrates_min: float = Field(ge=0)
    carbohydrates_max: float = Field(ge=0)
    fat_min: float = Field(ge=0)
    fat_max: float = Field(ge=0)
    fiber_min: float = Field(ge=0)
    fiber_max: float = Field(ge=0)


class NutritionProvenance(BaseModel):
    """Explicit metadata tracing data source, version, basis, and verification."""
    source: str
    record_id: str
    basis: str  # "verified", "composite_recipe_ifct", "user_confirmed", "provisional"
    confidence: float = Field(ge=0, le=1)
    notes: List[str] = Field(default_factory=list)


class MealItem(BaseModel):
    """A distinct food item localized and recognized within the meal."""
    canonical_id: str
    name: str
    hindi_name: Optional[str] = None
    category: Optional[str] = None
    quantity_grams: Optional[float] = Field(default=None, gt=0)
    quantity_range_grams: Optional[List[float]] = None  # [min_g, max_g]
    quantity_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    portion_source: Optional[Literal["model_predicted", "heuristic_geometry", "user_confirmed"]] = None
    identification_confidence: float = Field(ge=0, le=1)
    cooking_method: Optional[str] = None
    ingredients: List[str] = Field(default_factory=list)
    mask: Optional[BoundingMask] = None
    bounding_box: Optional[BoundingBox] = None
    nutrition: Optional[NutritionValues] = None
    uncertainty: Optional[NutritionUncertainty] = None
    provenance: List[NutritionProvenance] = Field(default_factory=list)


class MealNutrition(BaseModel):
    """Aggregate total meal nutrition and itemized list."""
    total: NutritionValues
    total_uncertainty: Optional[NutritionUncertainty] = None
    items: List[MealItem]


class MealAnalysis(BaseModel):
    """Complete multimodal meal analysis response."""
    request_id: str
    model_mode: str
    model_name: str = "Nutrify-India"
    is_simulated: bool = False
    items: List[MealItem]
    nutrition: MealNutrition
    warnings: List[str] = Field(default_factory=list)
    inference_latency_ms: Optional[float] = None


class AnalyzeRequest(BaseModel):
    """Payload for submitting a meal image for multimodal analysis."""
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    prompt: str = "Identify all visible Indian dishes, segment each item, infer cooking method and ingredients, and estimate portion size and nutrition."
    model_mode: Optional[str] = None
    remote_url: Optional[str] = None
    plate_diameter_cm: Optional[float] = Field(default=26.0, gt=10.0, lt=50.0, description="Reference plate diameter for portion scaling.")


class CorrectionItem(BaseModel):
    """User modification to a specific food item's identity or portion weight."""
    canonical_id: str
    quantity_grams: float = Field(gt=0)
    custom_name: Optional[str] = None
    cooking_method: Optional[str] = None


class CorrectionRequest(BaseModel):
    """Payload to recalculate nutrition when user manually corrects items."""
    items: List[CorrectionItem]


class RAGQueryRequest(BaseModel):
    """Query payload for the 4-level food & nutrition knowledge retrieval."""
    query: str
    level: Optional[Literal["identity", "recipe", "nutrition", "knowledge", "all"]] = "all"
    top_k: int = Field(default=3, ge=1, le=10)


class RAGSearchResult(BaseModel):
    canonical_id: str
    dish_name: str
    level: str
    score: float
    data: Dict[str, Any]


class RAGQueryResponse(BaseModel):
    query: str
    results: List[RAGSearchResult]


class ModelStatusResponse(BaseModel):
    available_adapters: List[str]
    active_adapter: str
    is_gpu_available: bool
    vram_free_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
