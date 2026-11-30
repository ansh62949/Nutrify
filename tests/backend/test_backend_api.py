"""
Backend API Unit and Integration Tests.
Verifies all FastAPI route contracts exposed by backend.main:app in-process.
"""
import unittest
from unittest.mock import MagicMock, patch

from backend.main import app
from backend.main import (
    health,
    model_status,
    list_categories,
    list_taxonomy_foods,
    lookup_nutrition,
    rag_retrieve,
    analyze,
    correct,
)
from nutrify.schemas import (
    AnalyzeRequest,
    CorrectionItem,
    CorrectionRequest,
    RAGQueryRequest,
)
from backend.services import NutritionService, VisionService, RetrievalService


class TestBackendEndpoints(unittest.TestCase):
    def test_app_instance(self):
        self.assertIsNotNone(app)
        self.assertEqual(app.title, "Nutrify API")

    def test_health_check(self):
        h = health()
        self.assertEqual(h.get("status"), "healthy")
        self.assertEqual(h.get("service"), "Nutrify")

    def test_models_status(self):
        m = model_status()
        self.assertIn("mock", m.available_adapters)
        self.assertIn("remote", m.available_adapters)

    def test_models_status_surfaces_cuda_errors(self):
        torch = MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.mem_get_info.side_effect = RuntimeError("CUDA status unavailable")

        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "CUDA status unavailable"):
                model_status()

    def test_taxonomy_categories(self):
        cats = list_categories()
        self.assertIsInstance(cats, list)
        self.assertTrue(len(cats) >= 5)
        self.assertIn("breads_and_cereals", cats)

    def test_taxonomy_foods(self):
        foods = list_taxonomy_foods()
        self.assertIsInstance(foods, list)
        self.assertTrue(len(foods) >= 70)
        canonical_ids = [f["canonical_id"] for f in foods]
        self.assertIn("roti", canonical_ids)
        self.assertIn("dal_makhani", canonical_ids)
        self.assertIn("masala_dosa", canonical_ids)

    def test_nutrition_lookup(self):
        res = lookup_nutrition("dal_tadka")
        self.assertEqual(res["canonical_id"], "dal_tadka")
        self.assertEqual(res["ifct_code"], "IFCT-B021")
        self.assertEqual(res["per_100g"]["calories_kcal"], 118.0)

    def test_rag_retrieval(self):
        req = RAGQueryRequest(query="butter chicken", level="knowledge", top_k=2)
        res = rag_retrieve(req)
        self.assertTrue(len(res.results) > 0)
        self.assertEqual(res.results[0].canonical_id, "butter_chicken")

    def test_analyze_and_correct(self):
        valid_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        an_req = AnalyzeRequest(image_base64=valid_b64, model_mode="mock", prompt="Identify meal")
        meal = analyze(an_req)
        self.assertTrue(len(meal.items) >= 4)
        self.assertTrue(meal.nutrition.total.calories_kcal > 0)

        # Human-in-the-loop correction test
        corr_req = CorrectionRequest(
            analysis_id="test_analysis_001",
            items=[
                CorrectionItem(canonical_id="roti", quantity_grams=80.0),
                CorrectionItem(canonical_id="dal_tadka", quantity_grams=200.0),
            ],
        )
        corr_meal = correct(corr_req)
        self.assertEqual(len(corr_meal.items), 2)
        self.assertEqual(corr_meal.items[0].portion_source, "user_confirmed")
        self.assertTrue(corr_meal.total.calories_kcal > 300)

    def test_backend_services(self):
        # NutritionService
        item = NutritionService.get_nutrition_for_dish("roti", 100.0)
        self.assertEqual(item.canonical_id, "roti")
        self.assertIsNotNone(item.nutrition)
        self.assertAlmostEqual(item.nutrition.calories_kcal, 264.0)

        # VisionService
        v_service = VisionService()
        self.assertIsNotNone(v_service.pipeline)

        # RetrievalService
        r_service = RetrievalService()
        rag_out = r_service.search("paneer")
        self.assertIn("level_1_identity", rag_out)


if __name__ == "__main__":
    unittest.main()
