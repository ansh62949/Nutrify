"""Nutrition Calculation and IFCT Scaling Service."""
from typing import List
from nutrify.nutrition import (
    NutritionCalculator,
    MealItem,
    MealNutrition,
    IFCT_NUTRITION_DATABASE,
)

class NutritionService:
    def __init__(self):
        self.calc = NutritionCalculator()

    @staticmethod
    def get_nutrition_for_dish(canonical_id: str, portion_grams: float) -> MealItem:
        calc = NutritionCalculator()
        item = MealItem(
            canonical_id=canonical_id,
            name=canonical_id,
            quantity_grams=portion_grams,
            identification_confidence=1.0,
        )
        return calc.calculate_item(item)

    @staticmethod
    def calculate_meal(items: List[MealItem]) -> MealNutrition:
        calc = NutritionCalculator()
        return calc.calculate_meal(items)

    @staticmethod
    def list_known_foods() -> List[str]:
        return sorted(list(IFCT_NUTRITION_DATABASE.keys()))
