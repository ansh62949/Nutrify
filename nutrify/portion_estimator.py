r"""Portion Size and Weight Estimation Engine for Indian Meals.

Treats portion estimation as an independent research component.
Combines:
1. Segmentation mask pixel area / relative area coverage.
2. Plate-relative scale referencing (assumed 26 cm thali plate or standard 150ml katori).
3. Food item volumetric density ($g / cm^3$) and typical serving geometry.
4. Food category specific heuristics (e.g., flatbread count vs liquid dal volume).
5. Explicit estimation states and uncertainty interval modeling ($min\_g$, $max\_g$).
6. Disclosure of single-view uncalibrated camera scale limitations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional, Tuple

from .schemas import BoundingBox, BoundingMask
from .taxonomy import get_food_by_id


class PortionState(str, Enum):
    """Explicit lifecycle state of a portion estimate."""
    MODEL_ESTIMATE = "MODEL_ESTIMATE"
    GEOMETRY_ESTIMATE = "GEOMETRY_ESTIMATE"
    USER_CONFIRMED = "USER_CONFIRMED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class PortionEstimateResult:
    """Structured portion estimation result with explicit assumptions."""
    estimated_grams: Optional[float]
    lower_bound_g: Optional[float]
    upper_bound_g: Optional[float]
    confidence: float
    state: PortionState
    method: str  # "mask_geometry", "bbox_geometry", "reference_serving", "user_confirmed", "unavailable"
    assumptions: List[str] = field(default_factory=list)
    is_calibrated: bool = False


class PortionEstimator:
    """Calculates estimated portion weight in grams, uncertainty bounds, and assumptions."""

    def __init__(self, default_plate_diameter_cm: float = 26.0):
        self.default_plate_diameter_cm = default_plate_diameter_cm
        # Standard plate area in cm^2 = pi * (d / 2)^2
        self.plate_area_cm2 = math.pi * ((self.default_plate_diameter_cm / 2.0) ** 2)

    def estimate_detailed(
        self,
        canonical_id: str,
        mask: Optional[BoundingMask] = None,
        bbox: Optional[BoundingBox] = None,
        plate_diameter_cm: Optional[float] = None,
    ) -> PortionEstimateResult:
        """Estimate weight in grams with explicit assumptions and state."""
        food_def = get_food_by_id(canonical_id)
        if food_def is None:
            # Unknown food cannot have a reliable density or depth inferred
            return PortionEstimateResult(
                estimated_grams=None,
                lower_bound_g=None,
                upper_bound_g=None,
                confidence=0.0,
                state=PortionState.UNAVAILABLE,
                method="unavailable",
                assumptions=[
                    f"Unknown food '{canonical_id}': density and geometry undefined.",
                    "Single 2D camera view has no metric scale calibration.",
                ],
                is_calibrated=False,
            )

        plate_d = plate_diameter_cm or self.default_plate_diameter_cm
        plate_area = math.pi * ((plate_d / 2.0) ** 2)
        base_density = food_def.density_g_per_cm3
        typical_g = food_def.typical_serving_g

        assumptions = [
            f"Reference plate diameter assumed at {plate_d:.1f} cm (uncalibrated single view).",
            f"Volumetric density for '{canonical_id}' assumed at {base_density:.2f} g/cm³.",
        ]

        # Case 1: Segmentation mask area is available
        if mask and mask.area_percentage is not None and mask.area_percentage > 0:
            fraction = mask.area_percentage / 100.0
            item_surface_area_cm2 = fraction * plate_area

            # Estimate depth based on culinary category
            if food_def.category == "breads_and_cereals":
                est_depth_cm = 0.4
                volume_cm3 = item_surface_area_cm2 * est_depth_cm
                raw_grams = volume_cm3 * base_density
                estimated_grams = max(25.0, round(raw_grams, 1))
                uncertainty_factor = 0.20
                confidence = 0.82
                assumptions.append(f"Flatbread depth assumed at {est_depth_cm} cm.")
            elif food_def.category in ("dals_and_lentils", "soups_and_stews", "legumes_and_beans"):
                est_depth_cm = 2.8
                volume_cm3 = item_surface_area_cm2 * est_depth_cm
                raw_grams = volume_cm3 * base_density
                estimated_grams = max(40.0, round(raw_grams, 1))
                uncertainty_factor = 0.22
                confidence = 0.78
                assumptions.append(f"Katori bowl fluid depth assumed at {est_depth_cm} cm.")
            elif food_def.category in ("rice_dishes", "biryani_and_pulao"):
                est_depth_cm = 2.4
                volume_cm3 = item_surface_area_cm2 * est_depth_cm
                raw_grams = volume_cm3 * base_density
                estimated_grams = max(50.0, round(raw_grams, 1))
                uncertainty_factor = 0.18
                confidence = 0.80
                assumptions.append(f"Rice mound depth assumed at {est_depth_cm} cm.")
            elif food_def.category in ("snacks_and_chaat", "sweets_and_desserts"):
                est_depth_cm = 2.2
                volume_cm3 = item_surface_area_cm2 * est_depth_cm
                raw_grams = volume_cm3 * base_density
                estimated_grams = max(30.0, round(raw_grams, 1))
                uncertainty_factor = 0.25
                confidence = 0.75
                assumptions.append(f"3D solid snack depth assumed at {est_depth_cm} cm.")
            else:
                est_depth_cm = 2.0
                volume_cm3 = item_surface_area_cm2 * est_depth_cm
                raw_grams = volume_cm3 * base_density
                estimated_grams = max(40.0, round(raw_grams, 1))
                uncertainty_factor = 0.20
                confidence = 0.72
                assumptions.append(f"General dish depth assumed at {est_depth_cm} cm.")

            min_g = max(10.0, round(estimated_grams * (1.0 - uncertainty_factor), 1))
            max_g = round(estimated_grams * (1.0 + uncertainty_factor), 1)

            return PortionEstimateResult(
                estimated_grams=estimated_grams,
                lower_bound_g=min_g,
                upper_bound_g=max_g,
                confidence=confidence,
                state=PortionState.GEOMETRY_ESTIMATE,
                method="mask_geometry",
                assumptions=assumptions,
                is_calibrated=False,
            )

        # Case 2: Only bounding box available
        if bbox is not None:
            width_frac = abs(bbox.xmax - bbox.xmin)
            height_frac = abs(bbox.ymax - bbox.ymin)
            bbox_area_frac = width_frac * height_frac
            item_surface_area_cm2 = bbox_area_frac * 0.65 * plate_area
            est_depth_cm = 2.0
            volume_cm3 = item_surface_area_cm2 * est_depth_cm
            raw_grams = volume_cm3 * base_density
            estimated_grams = max(30.0, round(raw_grams, 1))
            uncertainty_factor = 0.30
            confidence = 0.60
            assumptions.extend([
                "Bounding box bounding fill-ratio assumed at 65%.",
                f"Depth assumed at {est_depth_cm} cm.",
            ])
            min_g = max(10.0, round(estimated_grams * (1.0 - uncertainty_factor), 1))
            max_g = round(estimated_grams * (1.0 + uncertainty_factor), 1)
            return PortionEstimateResult(
                estimated_grams=estimated_grams,
                lower_bound_g=min_g,
                upper_bound_g=max_g,
                confidence=confidence,
                state=PortionState.GEOMETRY_ESTIMATE,
                method="bbox_geometry",
                assumptions=assumptions,
                is_calibrated=False,
            )

        # Case 3: No geometric cues; fallback to category reference serving
        estimated_grams = typical_g
        uncertainty_factor = 0.35
        confidence = 0.45
        min_g = max(10.0, round(estimated_grams * (1.0 - uncertainty_factor), 1))
        max_g = round(estimated_grams * (1.0 + uncertainty_factor), 1)
        assumptions.append(f"No geometric cue available; standard typical serving of {typical_g:.1f}g applied.")
        return PortionEstimateResult(
            estimated_grams=estimated_grams,
            lower_bound_g=min_g,
            upper_bound_g=max_g,
            confidence=confidence,
            state=PortionState.GEOMETRY_ESTIMATE,
            method="reference_serving",
            assumptions=assumptions,
            is_calibrated=False,
        )

    def estimate_from_mask_and_category(
        self,
        canonical_id: str,
        mask: Optional[BoundingMask] = None,
        bbox: Optional[BoundingBox] = None,
        plate_diameter_cm: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[List[float]], float]:
        """Estimate weight in grams, [min_grams, max_grams], and confidence.

        Backward-compatible tuple interface wrapping estimate_detailed.
        """
        res = self.estimate_detailed(
            canonical_id=canonical_id,
            mask=mask,
            bbox=bbox,
            plate_diameter_cm=plate_diameter_cm,
        )
        if res.state == PortionState.UNAVAILABLE or res.estimated_grams is None:
            return None, None, 0.0

        return res.estimated_grams, [res.lower_bound_g or 0.0, res.upper_bound_g or 0.0], res.confidence
