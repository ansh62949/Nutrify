"""Multimodal Meal Intelligence Pipeline for Nutrify.

Orchestrates:
1. Multimodal visual recognition & reasoning (via VisionLanguageAdapter).
2. Plate-relative portion estimation & uncertainty modeling (via PortionEstimator).
3. Deterministic IFCT 2017 nutrient calculation & provenance (via NutritionCalculator).
4. Multi-level food & nutrition intelligence retrieval (via MultiLevelFoodRAG).
5. Interactive human-in-the-loop corrections for food identity and portion weights.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import List, Optional

from ml.adapters import build_adapter
from .nutrition import NutritionCalculator
from .portion_estimator import PortionEstimator
from .rag import MultiLevelFoodRAG
from .schemas import (
    CorrectionRequest,
    MealAnalysis,
    MealItem,
    MealNutrition,
)
from .taxonomy import resolve_food, get_food_by_id


class MealAnalysisPipeline:
    """Orchestrates end-to-end meal image analysis and nutrition calculation."""

    def __init__(
        self,
        nutrition_calculator: Optional[NutritionCalculator] = None,
        portion_estimator: Optional[PortionEstimator] = None,
        rag_engine: Optional[MultiLevelFoodRAG] = None,
    ):
        self.nutrition_calculator = nutrition_calculator or NutritionCalculator()
        self.portion_estimator = portion_estimator or PortionEstimator()
        self.rag_engine = rag_engine or MultiLevelFoodRAG()

    def analyze(
        self,
        image: Optional[str],
        prompt: str,
        mode: Optional[str] = None,
        remote_url: Optional[str] = None,
        plate_diameter_cm: Optional[float] = None,
    ) -> MealAnalysis:
        """Execute multimodal meal understanding."""
        start_time = time.perf_counter()
        selected_mode = mode or os.getenv("MODEL_MODE", "mock")

        # 1. Vision-Language Analysis
        adapter = build_adapter(selected_mode, remote_url=remote_url)
        candidates = adapter.analyze(image, prompt)

        # 2. Item Grounding & Portion Estimation
        meal_items: List[MealItem] = []
        for candidate in candidates:
            # Resolve to Indian Food Taxonomy
            food_def = get_food_by_id(candidate.canonical_id) or resolve_food(candidate.name)
            cid = food_def.canonical_id if food_def else candidate.canonical_id
            name = food_def.english_name if food_def else candidate.name
            hindi_name = food_def.hindi_name if food_def else candidate.hindi_name
            category = food_def.category if food_def else candidate.category
            method = candidate.cooking_method or (food_def.cooking_method if food_def else None)
            ingredients = candidate.likely_ingredients or (list(food_def.primary_ingredients) if food_def else [])

            # Estimate portion if not already estimated
            if candidate.estimated_grams is not None and candidate.estimated_grams > 0:
                est_grams = candidate.estimated_grams
                # Honest uncertainty: If model does not provide a confidence, store None (not arbitrary 0.80).
                # Use a wide default range (+/-35%) clearly labelled as a default assumption, not measured.
                q_conf = candidate.quantity_confidence  # None if model did not provide one
                q_range = [round(est_grams * 0.65, 1), round(est_grams * 1.35, 1)]
                portion_src = candidate.portion_source or "model_predicted"
            else:
                est_grams, q_range, q_conf = self.portion_estimator.estimate_from_mask_and_category(
                    canonical_id=cid,
                    mask=candidate.mask,
                    bbox=candidate.bounding_box,
                    plate_diameter_cm=plate_diameter_cm,
                )
                portion_src = "heuristic_geometry" if est_grams is not None else "UNAVAILABLE"

            item = MealItem(
                canonical_id=cid,
                name=name,
                hindi_name=hindi_name,
                category=category,
                quantity_grams=est_grams,
                quantity_range_grams=q_range,
                quantity_confidence=q_conf,
                portion_source=portion_src,
                identification_confidence=candidate.confidence,
                cooking_method=method,
                ingredients=ingredients,
                mask=candidate.mask,
                bounding_box=candidate.bounding_box,
            )
            meal_items.append(item)

        # 3. Deterministic Nutrition Calculation (IFCT 2017)
        calculated_nutrition = self.nutrition_calculator.calculate_meal(meal_items)

        # 4. Warnings and Observability
        warnings = []
        is_simulated = (selected_mode == "mock")
        if is_simulated:
            warnings.append(
                "SIMULATED RESULT, image not analyzed. Mock adapter active for local testing."
            )
        if any(item.nutrition is None for item in calculated_nutrition.items):
            warnings.append("Some meal items could not be mapped to verified IFCT nutrition records.")

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return MealAnalysis(
            request_id=str(uuid.uuid4()),
            model_mode=selected_mode,
            model_name="Nutrify",
            is_simulated=is_simulated,
            items=calculated_nutrition.items,
            nutrition=calculated_nutrition,
            warnings=warnings,
            inference_latency_ms=elapsed_ms,
        )

    def recalculate_with_corrections(
        self,
        correction_request: CorrectionRequest,
    ) -> MealNutrition:
        """Interactive human-in-the-loop endpoint: recalculate deterministic nutrition
        when a user corrects food identities or modifies portion weights.
        """
        items: List[MealItem] = []
        for corr in correction_request.items:
            food_def = get_food_by_id(corr.canonical_id) or resolve_food(corr.canonical_id)
            cid = food_def.canonical_id if food_def else corr.canonical_id
            name = corr.custom_name or (food_def.english_name if food_def else corr.canonical_id)
            hindi_name = food_def.hindi_name if food_def else None
            category = food_def.category if food_def else "user_corrected"
            method = corr.cooking_method or (food_def.cooking_method if food_def else "user_specified")
            ingredients = list(food_def.primary_ingredients) if food_def else []

            item = MealItem(
                canonical_id=cid,
                name=name,
                hindi_name=hindi_name,
                category=category,
                quantity_grams=corr.quantity_grams,
                quantity_range_grams=[corr.quantity_grams, corr.quantity_grams],
                quantity_confidence=1.0,  # User confirmed
                portion_source="user_confirmed",
                identification_confidence=1.0,  # User confirmed
                cooking_method=method,
                ingredients=ingredients,
            )
            items.append(item)

        return self.nutrition_calculator.calculate_meal(items)
