"""Deterministic High-Fidelity Mock Adapter for Nutrify.

Enables local testing, API validation, and UI evaluation on 8GB CPU laptops
without requiring GPU hardware or large multi-gigabyte checkpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nutrify.schemas import BoundingBox, BoundingMask, RecognitionCandidate
from .base import AdapterCapability, VisionLanguageAdapter


class MockNutrifyAdapter(VisionLanguageAdapter):
    """Deterministic mock adapter returning realistic Indian thali components."""

    capabilities = AdapterCapability(can_analyze=True, requires_gpu=False)

    def __init__(self):
        self.status = "READY"

    def analyze_image(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        del image, prompt

        # Realistic North Indian Thali components
        return [
            RecognitionCandidate(
                canonical_id="steamed_rice",
                name="Steamed Basmati Rice",
                hindi_name="उबला बासमती चावल",
                confidence=0.96,
                category="rice_dishes",
                cooking_method="boiled_steamed",
                likely_ingredients=["Basmati Rice", "Water", "Salt"],
                estimated_grams=150.0,
                quantity_confidence=0.88,
                portion_source="model_predicted",
                bounding_box=BoundingBox(ymin=0.45, xmin=0.45, ymax=0.88, xmax=0.85),
                mask=BoundingMask(
                    mask_id="mock_mask_rice",
                    width=640,
                    height=640,
                    area_pixels=45000,
                    area_percentage=11.0,
                    bounding_box=BoundingBox(ymin=0.45, xmin=0.45, ymax=0.88, xmax=0.85),
                    polygon=[[288.0, 288.0], [544.0, 288.0], [544.0, 563.0], [288.0, 563.0]],
                    model_name="MockFoodLMM",
                    prompt_type="multimodal",
                    confidence_score=0.96,
                ),
            ),
            RecognitionCandidate(
                canonical_id="dal_tadka",
                name="Dal Tadka",
                hindi_name="दाल तड़का",
                confidence=0.94,
                category="dals_and_lentils",
                cooking_method="boiled_and_tempered_tadka",
                likely_ingredients=["Toor Dal", "Ghee", "Cumin", "Garlic", "Tomato", "Green Chili"],
                estimated_grams=180.0,
                quantity_confidence=0.85,
                portion_source="model_predicted",
                bounding_box=BoundingBox(ymin=0.10, xmin=0.50, ymax=0.45, xmax=0.85),
                mask=BoundingMask(
                    mask_id="mock_mask_dal",
                    width=640,
                    height=640,
                    area_pixels=38000,
                    area_percentage=9.3,
                    bounding_box=BoundingBox(ymin=0.10, xmin=0.50, ymax=0.45, xmax=0.85),
                    polygon=[[320.0, 64.0], [544.0, 64.0], [544.0, 288.0], [320.0, 288.0]],
                    model_name="MockFoodLMM",
                    prompt_type="multimodal",
                    confidence_score=0.94,
                ),
            ),
            RecognitionCandidate(
                canonical_id="roti",
                name="Roti / Phulka",
                hindi_name="रोटी / फुल्का",
                confidence=0.95,
                category="breads_and_cereals",
                cooking_method="dry_roasting_and_open_flame",
                likely_ingredients=["Whole Wheat Atta", "Water", "Desi Ghee"],
                estimated_grams=80.0,
                quantity_confidence=0.90,
                portion_source="model_predicted",
                bounding_box=BoundingBox(ymin=0.35, xmin=0.10, ymax=0.85, xmax=0.45),
                mask=BoundingMask(
                    mask_id="mock_mask_roti",
                    width=640,
                    height=640,
                    area_pixels=52000,
                    area_percentage=12.7,
                    bounding_box=BoundingBox(ymin=0.35, xmin=0.10, ymax=0.85, xmax=0.45),
                    polygon=[[64.0, 224.0], [288.0, 224.0], [288.0, 544.0], [64.0, 544.0]],
                    model_name="MockFoodLMM",
                    prompt_type="multimodal",
                    confidence_score=0.95,
                ),
            ),
            RecognitionCandidate(
                canonical_id="paneer_butter_masala",
                name="Paneer Butter Masala",
                hindi_name="पनीर बटर मसाला",
                confidence=0.91,
                category="paneer_specialties",
                cooking_method="simmered_creamy_gravy",
                likely_ingredients=["Fresh Paneer", "Butter", "Dairy Cream", "Tomato Purée", "Cashew Paste", "Kasuri Methi"],
                estimated_grams=200.0,
                quantity_confidence=0.82,
                portion_source="model_predicted",
                bounding_box=BoundingBox(ymin=0.08, xmin=0.12, ymax=0.38, xmax=0.46),
                mask=BoundingMask(
                    mask_id="mock_mask_paneer",
                    width=640,
                    height=640,
                    area_pixels=42000,
                    area_percentage=10.3,
                    bounding_box=BoundingBox(ymin=0.08, xmin=0.12, ymax=0.38, xmax=0.46),
                    polygon=[[76.0, 51.0], [294.0, 51.0], [294.0, 243.0], [76.0, 243.0]],
                    model_name="MockFoodLMM",
                    prompt_type="multimodal",
                    confidence_score=0.91,
                ),
            ),
        ]

    def get_status(self) -> Dict[str, Any]:
        return {
            "adapter_class": "MockNutrifyAdapter",
            "status": "READY",
            "environment": "CPU-Laptop-Mock",
            "capabilities": {
                "can_analyze": True,
                "can_segment": False,
                "requires_gpu": False,
            },
        }


# Backward-compatible alias
MockFoodLMMAdapter = MockNutrifyAdapter


# Backward-compatible alias
MockFoodLMMAdapter = MockNutrifyAdapter
