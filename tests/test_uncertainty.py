"""Unit tests for the 3-component combined uncertainty and meal propagation."""
import unittest

from nutrify.nutrition import NutritionCalculator
from nutrify.schemas import MealItem


class TestUncertaintyModeling(unittest.TestCase):
    def setUp(self):
        self.calc = NutritionCalculator()

    def test_hand_computed_single_item_uncertainty(self):
        """Verify Item 1: Roti, 100g, portion_range=[65.0, 135.0], id_conf=0.90."""
        item = MealItem(
            canonical_id="roti",
            name="Phulka / Whole Wheat Roti",
            quantity_grams=100.0,
            quantity_range_grams=[65.0, 135.0],
            identification_confidence=0.90,
        )
        calculated = self.calc.calculate_item(item)

        self.assertIsNotNone(calculated.nutrition)
        self.assertIsNotNone(calculated.uncertainty)

        # Expected values from hand calculation:
        # sigma_db = 0.08
        # sigma_portion = (135 - 65) / (2 * 100) = 0.35
        # sigma_id = 1.0 - 0.90 = 0.10
        # sigma_rel = sqrt(0.08^2 + 0.35^2 + 0.10^2) = sqrt(0.1389) ~= 0.3726929
        # delta = 264.0 * 0.3726929 ~= 98.3909
        # calories_min = round(264.0 - 98.3909, 1) = 165.6
        # calories_max = round(264.0 + 98.3909, 1) = 362.4
        self.assertAlmostEqual(calculated.uncertainty.calories_min, 165.6, places=1)
        self.assertAlmostEqual(calculated.uncertainty.calories_max, 362.4, places=1)

    def test_low_confidence_widens_interval(self):
        """Verify that lower identification confidence widens the uncertainty bounds."""
        high_conf_item = MealItem(
            canonical_id="roti",
            name="Roti High Conf",
            quantity_grams=100.0,
            quantity_range_grams=[75.0, 125.0],
            identification_confidence=0.98,
        )
        low_conf_item = MealItem(
            canonical_id="roti",
            name="Roti Low Conf",
            quantity_grams=100.0,
            quantity_range_grams=[75.0, 125.0],
            identification_confidence=0.40,
        )

        res_high = self.calc.calculate_item(high_conf_item)
        res_low = self.calc.calculate_item(low_conf_item)

        span_high = res_high.uncertainty.calories_max - res_high.uncertainty.calories_min
        span_low = res_low.uncertainty.calories_max - res_low.uncertainty.calories_min
        self.assertGreater(span_low, span_high, "Low confidence must expand uncertainty bounds.")

    def test_hand_computed_two_dish_meal_propagation(self):
        """Verify meal level root-sum-square uncertainty propagation matches hand calculations."""
        item1 = MealItem(
            canonical_id="roti",
            name="Roti",
            quantity_grams=100.0,
            quantity_range_grams=[65.0, 135.0],
            identification_confidence=0.90,
        )
        item2 = MealItem(
            canonical_id="dal_tadka",
            name="Dal Tadka",
            quantity_grams=200.0,
            quantity_range_grams=[130.0, 270.0],
            identification_confidence=0.80,
        )

        meal = self.calc.calculate_meal([item1, item2])
        self.assertEqual(meal.total.calories_kcal, 500.0)

        # Hand calculation:
        # Item 1 (roti): sigma_db=0.08, sigma_p=0.35, sigma_id=0.10 -> sigma_rel ~= 0.3727 -> delta1 ~= 98.39
        # Item 2 (dal_tadka): sigma_db=0.10, sigma_p=0.35, sigma_id=0.20 -> sigma_rel ~= 0.4153 -> delta2 ~= 98.02
        # meal_delta = sqrt(delta1^2 + delta2^2) = sqrt(98.39^2 + 98.02^2) = sqrt(19288.33) ~= 138.88
        # total_min = 500.0 - 138.9 = 361.1
        # total_max = 500.0 + 138.9 = 638.9
        self.assertIsNotNone(meal.total_uncertainty)
        self.assertAlmostEqual(meal.total_uncertainty.calories_min, 361.1, places=1)
        self.assertAlmostEqual(meal.total_uncertainty.calories_max, 638.9, places=1)


if __name__ == "__main__":
    unittest.main()
