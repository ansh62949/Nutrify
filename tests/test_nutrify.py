"""Comprehensive Unit and Integration Tests for Nutrify.

Feasible on Local CPU with 8GB RAM without GPU dependencies.
Tests:
1. Indian Food Taxonomy & Multilingual Alias Resolution (70+ dishes, 13 categories).
2. IFCT 2017 Grounded Deterministic Nutrition Scaling & Uncertainty Bounds.
3. Ingredient-Level Composite Recipe Modeling & Arithmetic.
4. Portion Weight Estimation Engine from Segmentation & Geometric Cues.
5. Explicit Portion Estimation States (MODEL_ESTIMATE, GEOMETRY_ESTIMATE, UNAVAILABLE).
6. Multi-Level RAG Knowledge Retrieval & Evaluation Metrics (MRR / Precision@K).
7. Multimodal Pipeline & Mock Adapter Execution.
8. Interactive Human-in-the-Loop Corrections & Portion Attribution.
9. Model Adapters (LISA, CLIP, SAM ViT-H, vLLM missing-value policy).
10. Multimodal Data Collator & CPU Training Dry-Run.
11. FastAPI REST API Endpoints direct route testing.
12. Dataset Formatting and Split Utilities.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from ml.adapters import (
    CLIPEmbeddingAdapter,
    ModelNotConfiguredError,
    ModelAdapterError,
    NutrifyLisaAdapter,
    SAMViTHAdapter,
    VLLMClientAdapter,
    build_adapter,
)
from ml.datasets.data_formatter import (
    format_indian_meal_annotation,
    split_dataset_manifest,
)
from ml.datasets.indian_food_dataset import (
    IndianFoodDataCollator,
    IndianFoodDataset,
)
from nutrify.nutrition import (
    OFFICIAL_INGREDIENTS,
    CompositeRecipeRecord,
    NutritionCalculator,
    OfficialIngredientRecord,
    ProvisionalRecord,
    RecipeIngredientItem,
    canonicalize_item,
    compute_composite_recipe,
)
from nutrify.pipeline import MealAnalysisPipeline
from nutrify.portion_estimator import PortionEstimator, PortionState
from nutrify.rag import MultiLevelFoodRAG
from nutrify.schemas import (
    BoundingBox,
    BoundingMask,
    CorrectionItem,
    CorrectionRequest,
    MealItem,
)
from nutrify.taxonomy import (
    INDIAN_FOOD_TAXONOMY,
    get_categories,
    resolve_food,
)
from tools.validate_indian_dataset import validate_manifest_pair


def create_synthetic_manifest(directory: str) -> tuple[Path, Path]:
    project_root = Path(__file__).resolve().parent.parent
    source_manifest = project_root / "data" / "indian_food" / "sample_manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    image_path = Path(directory) / "synthetic_fixture.png"
    Image.new("RGB", (1024, 1024), color=(220, 180, 120)).save(image_path)
    for sample in manifest["samples"]:
        sample["image"] = str(image_path)

    manifest_path = Path(directory) / "synthetic_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, image_path


class TestIndianFoodTaxonomy(unittest.TestCase):
    """Test multilingual resolution and category coverage."""

    def test_canonical_and_alias_resolution(self):
        self.assertEqual(canonicalize_item("chawal"), "steamed_rice")
        self.assertEqual(canonicalize_item("उबला चावल"), "steamed_rice")
        self.assertEqual(canonicalize_item("roti"), "roti")
        self.assertEqual(canonicalize_item("चपाती"), "roti")
        self.assertEqual(canonicalize_item("phulka"), "roti")
        self.assertEqual(canonicalize_item("butter chicken"), "butter_chicken")
        self.assertEqual(canonicalize_item("paneer makhani"), "paneer_butter_masala")
        self.assertEqual(canonicalize_item("masala dosa"), "masala_dosa")
        self.assertEqual(canonicalize_item("sambhar"), "sambar")
        self.assertEqual(canonicalize_item("kanda poha"), "kanda_poha")

    def test_substring_phrase_matching(self):
        food = resolve_food("a bowl of dal tadka with ghee")
        self.assertIsNotNone(food)
        self.assertEqual(food.canonical_id, "dal_tadka")

    def test_category_coverage(self):
        categories = get_categories()
        self.assertGreaterEqual(len(categories), 13)
        self.assertIn("breads_and_cereals", categories)
        self.assertIn("rice_dishes", categories)
        self.assertIn("biryani_and_pulao", categories)
        self.assertIn("dals_and_lentils", categories)
        self.assertIn("legumes_and_beans", categories)
        self.assertIn("south_indian_breakfast", categories)
        self.assertIn("soups_and_stews", categories)
        self.assertIn("breakfast_and_snacks", categories)
        self.assertIn("paneer_specialties", categories)
        self.assertIn("vegetable_curries", categories)
        self.assertIn("snacks_and_chaat", categories)
        self.assertIn("non_vegetarian_curries", categories)
        self.assertIn("sweets_and_desserts", categories)

    def test_food_definitions_integrity(self):
        self.assertGreaterEqual(len(INDIAN_FOOD_TAXONOMY), 70)
        for food in INDIAN_FOOD_TAXONOMY:
            self.assertTrue(food.canonical_id)
            self.assertTrue(food.english_name)
            self.assertTrue(food.hindi_name)
            self.assertGreater(food.typical_serving_g, 0)
            self.assertGreater(food.density_g_per_cm3, 0)
            self.assertTrue(food.ifct_code.startswith("IFCT-"))


class TestNutritionEngine(unittest.TestCase):
    """Test deterministic IFCT 2017 calculation, scaling, and uncertainty."""

    def setUp(self):
        self.calc = NutritionCalculator()

    def test_deterministic_scaling_formula(self):
        # 100g Dal Tadka = 118 kcal, 5.8g protein, 14.5g carbs, 4.2g fat, 4.1g fiber
        item = MealItem(
            canonical_id="dal_tadka",
            name="Dal Tadka",
            quantity_grams=200.0,
            identification_confidence=0.95,
        )
        calculated = self.calc.calculate_item(item)
        self.assertIsNotNone(calculated.nutrition)
        self.assertEqual(calculated.nutrition.calories_kcal, 236.0)
        self.assertEqual(calculated.nutrition.protein_g, 11.60)
        self.assertEqual(calculated.nutrition.carbohydrates_g, 29.0)
        self.assertEqual(calculated.nutrition.fat_g, 8.4)
        self.assertEqual(calculated.nutrition.fiber_g, 8.2)

    def test_uncertainty_interval_bounds(self):
        item = MealItem(
            canonical_id="roti",
            name="Roti",
            quantity_grams=40.0,
            identification_confidence=0.9,
        )
        calculated = self.calc.calculate_item(item)
        self.assertIsNotNone(calculated.uncertainty)
        self.assertLess(calculated.uncertainty.calories_min, calculated.nutrition.calories_kcal)
        self.assertGreater(calculated.uncertainty.calories_max, calculated.nutrition.calories_kcal)

    def test_provenance_tracking(self):
        item = MealItem(
            canonical_id="steamed_rice",
            name="Steamed Basmati Rice",
            quantity_grams=150.0,
            identification_confidence=0.9,
        )
        calculated = self.calc.calculate_item(item)
        self.assertTrue(len(calculated.provenance) > 0)
        prov = calculated.provenance[0]
        self.assertIn("IFCT 2017", prov.source)
        self.assertTrue(prov.record_id)
        self.assertEqual(prov.basis, "verified_ifct")

    def test_meal_total_aggregation(self):
        item1 = MealItem(canonical_id="roti", name="Roti", quantity_grams=80.0, identification_confidence=0.9)
        item2 = MealItem(canonical_id="dal_tadka", name="Dal", quantity_grams=180.0, identification_confidence=0.9)
        meal = self.calc.calculate_meal([item1, item2])
        self.assertGreater(meal.total.calories_kcal, 0)
        self.assertGreater(meal.total.protein_g, 0)
        self.assertIsNotNone(meal.total_uncertainty)

    def test_official_ingredient_record_data_model(self):
        self.assertIn("A001", OFFICIAL_INGREDIENTS)
        wheat = OFFICIAL_INGREDIENTS["A001"]
        self.assertIsInstance(wheat, OfficialIngredientRecord)
        self.assertEqual(wheat.official_code, "A001")
        self.assertEqual(wheat.raw_cooked_state, "raw")
        self.assertTrue(wheat.per_100g_basis)
        self.assertGreater(wheat.calories_kcal, 300)
        self.assertEqual(wheat.nutrient_units["calories"], "kcal")

    def test_composite_recipe_calculation(self):
        # Create a test composite recipe: 50g Toor Dal (B021) + 10g Ghee (J007)
        recipe = CompositeRecipeRecord(
            recipe_id="TEST-DAL",
            recipe_name="Test Tempered Dal",
            ingredients=(
                RecipeIngredientItem(ingredient_code="B021", name="Toor Dal", raw_grams=50.0),
                RecipeIngredientItem(ingredient_code="J007", name="Ghee", raw_grams=10.0),
            ),
            cooking_yield_factor=2.0,  # 60g raw -> 120g cooked (yield factor 2.0x due to water)
        )
        nutrients = compute_composite_recipe(recipe)
        self.assertGreater(nutrients["calories_kcal"], 0)
        self.assertGreater(nutrients["protein_g"], 0)
        self.assertGreater(nutrients["fat_g"], 0)

    def test_provisional_record_creation(self):
        prov = ProvisionalRecord(
            provisional_id="PROV-CUSTOM",
            food_name="Custom Home Curry",
            calories_kcal=145.0,
            protein_g=4.2,
            carbohydrates_g=12.0,
            fat_g=8.5,
            fiber_g=2.1,
            confidence_notes="Estimated based on generic household oil usage",
        )
        self.assertEqual(prov.verification_status, "provisional_estimate")
        self.assertEqual(prov.provisional_id, "PROV-CUSTOM")


class TestPortionEstimationEngine(unittest.TestCase):
    """Test portion estimation from segmentation and category density."""

    def setUp(self):
        self.estimator = PortionEstimator(default_plate_diameter_cm=26.0)

    def test_mask_area_estimation(self):
        mask = BoundingMask(width=600, height=600, area_percentage=20.0)
        est_g, range_g, conf = self.estimator.estimate_from_mask_and_category(
            canonical_id="steamed_rice",
            mask=mask,
        )
        self.assertIsNotNone(est_g)
        self.assertGreater(est_g, 50.0)
        self.assertEqual(len(range_g), 2)
        self.assertLess(range_g[0], est_g)
        self.assertGreater(range_g[1], est_g)
        self.assertGreaterEqual(conf, 0.7)

    def test_bounding_box_estimation_fallback(self):
        bbox = BoundingBox(ymin=0.1, xmin=0.1, ymax=0.5, xmax=0.5)
        est_g, range_g, conf = self.estimator.estimate_from_mask_and_category(
            canonical_id="dal_tadka",
            bbox=bbox,
        )
        self.assertIsNotNone(est_g)
        self.assertGreater(est_g, 30.0)
        self.assertEqual(len(range_g), 2)

    def test_unknown_food_fallback(self):
        # Section 9: Unknown food must not return arbitrary default 150g; returns None / UNAVAILABLE
        est_g, range_g, conf = self.estimator.estimate_from_mask_and_category(
            canonical_id="unregistered_dish_xyz",
        )
        self.assertIsNone(est_g)
        self.assertIsNone(range_g)
        self.assertEqual(conf, 0.0)

        detailed = self.estimator.estimate_detailed("unregistered_dish_xyz")
        self.assertEqual(detailed.state, PortionState.UNAVAILABLE)
        self.assertIsNone(detailed.estimated_grams)
        self.assertFalse(detailed.is_calibrated)


class TestMultiLevelRAG(unittest.TestCase):
    """Test 4-level knowledge retrieval and relevance scoring."""

    def setUp(self):
        self.rag = MultiLevelFoodRAG()

    def test_level_1_identity_retrieval(self):
        results = self.rag.retrieve_level_1_identity("chawal", top_k=2)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].canonical_id, "steamed_rice")

    def test_level_2_recipe_retrieval(self):
        results = self.rag.retrieve_level_2_recipe("spinach cottage cheese palak", top_k=2)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].canonical_id, "palak_paneer")

    def test_level_3_nutrition_retrieval(self):
        results = self.rag.retrieve_level_3_nutrition("paneer butter masala", top_k=2)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].canonical_id, "paneer_butter_masala")
        self.assertIn("per_100g", results[0].data)

    def test_level_4_knowledge_retrieval(self):
        results = self.rag.retrieve_level_4_knowledge("samosa", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertIn("cultural_context", results[0].data)
        self.assertIn("healthy_swaps", results[0].data)

    def test_rag_evaluation_benchmark_35_cases(self):
        metrics = self.rag.evaluate_retrieval()
        self.assertEqual(metrics["test_cases_count"], 35)
        self.assertGreaterEqual(metrics["precision_at_1"], 0.90)
        self.assertGreaterEqual(metrics["precision_at_3"], 0.95)
        self.assertGreaterEqual(metrics["mean_reciprocal_rank_mrr"], 0.95)


class TestPipelineAndAdapters(unittest.TestCase):
    """Test inference pipeline, mock adapter, and correction handling."""

    def test_mock_pipeline_thali(self):
        pipeline = MealAnalysisPipeline()
        analysis = pipeline.analyze("mock_base64_image", "Analyze meal", mode="mock")
        self.assertEqual(analysis.model_mode, "mock")
        self.assertEqual(len(analysis.items), 4)
        self.assertGreater(analysis.nutrition.total.calories_kcal, 500)
        self.assertGreater(analysis.nutrition.total.protein_g, 20)
        self.assertIsNotNone(analysis.inference_latency_ms)

        # Verify portion source attribution
        for item in analysis.items:
            self.assertEqual(item.portion_source, "model_predicted")

    def test_portion_source_attribution_modes(self):
        pipeline = MealAnalysisPipeline()

        # Item without model predicted portion -> should use heuristic geometry
        custom_candidate = BoundingMask(width=640, height=640, area_percentage=18.0)
        est_g, _, _ = pipeline.portion_estimator.estimate_from_mask_and_category(
            canonical_id="dal_tadka",
            mask=custom_candidate,
        )
        self.assertIsNotNone(est_g)
        self.assertGreater(est_g, 30.0)

        # Correction request -> portion_source must be user_confirmed
        correction = CorrectionRequest(
            items=[CorrectionItem(canonical_id="roti", quantity_grams=80.0)]
        )
        recalculated = pipeline.recalculate_with_corrections(correction)
        self.assertEqual(recalculated.items[0].portion_source, "user_confirmed")

    def test_unsupported_adapter_error(self):
        with self.assertRaises(ValueError):
            build_adapter("invalid_adapter_xyz")

    def test_adapter_factory_passes_configured_endpoints_and_checkpoints(self):
        remote = build_adapter("remote", remote_url="https://models.example/infer")
        self.assertEqual(remote.endpoint, "https://models.example/infer")

        vllm = build_adapter("vllm", remote_url="http://localhost:9000/v1")
        self.assertEqual(vllm.base_url, "http://localhost:9000/v1")

        sam = build_adapter("sam", sam_weights="sam-vit-h.pth")
        self.assertEqual(sam.weights_path, "sam-vit-h.pth")

        sam2 = build_adapter(
            "sam2",
            sam_weights="sam2.pt",
            sam2_cfg="sam2.1_hiera_l.yaml",
        )
        self.assertEqual(sam2.checkpoint_path, "sam2.pt")
        self.assertEqual(sam2.model_cfg, "sam2.1_hiera_l.yaml")

    def test_vllm_serving_headers_only_use_configured_api_key(self):
        from ml.serving.serve_vllm import _request_headers

        with patch.dict("os.environ", {}, clear=True):
            self.assertNotIn("Authorization", _request_headers())
        with patch.dict("os.environ", {"VLLM_API_KEY": "configured-key"}, clear=True):
            self.assertEqual(
                _request_headers()["Authorization"],
                "Bearer configured-key",
            )

    def test_evaluation_harness_sends_manifest_image_bytes(self):
        from ml.evaluation.evaluate_models import run_evaluation
        from nutrify.schemas import RecognitionCandidate

        with tempfile.TemporaryDirectory() as directory:
            manifest_path, image_path = create_synthetic_manifest(directory)
            adapter = MagicMock()
            adapter.analyze.return_value = [
                RecognitionCandidate(
                    canonical_id="roti",
                    name="Roti",
                    confidence=0.9,
                )
            ]
            with patch("ml.evaluation.evaluate_models.build_adapter", return_value=adapter):
                summary = run_evaluation("vllm", manifest_path)

            sent_image = adapter.analyze.call_args_list[0].kwargs["image"]
            self.assertEqual(base64.b64decode(sent_image), image_path.read_bytes())
            self.assertEqual(summary["evaluated_samples"], 2)
            self.assertEqual(len(summary["sample_results"]), 2)

    def test_pytorch_lisa_adapter_safe_fallback(self):
        adapter = NutrifyLisaAdapter()
        structure = adapter.validate_cpu_structure()
        self.assertIn("LisaAdapter", structure["adapter_type"])
        self.assertEqual(structure["vision_tower"], "openai/clip-vit-large-patch14")

        # In CPU-only environment without weights, should raise ModelNotConfiguredError
        with self.assertRaises(ModelNotConfiguredError):
            adapter.analyze("image", "prompt")

    def test_clip_adapter_interface(self):
        adapter = CLIPEmbeddingAdapter()
        self.assertEqual(adapter.model_name, "openai/clip-vit-large-patch14")

    def test_sam_vit_h_adapter_interface(self):
        adapter = SAMViTHAdapter()
        status = adapter.get_status()
        self.assertEqual(status["adapter_class"], "SAMViTHAdapter")
        self.assertEqual(status["status"], "PREPARED_NOT_EXECUTED")

    def test_vllm_client_missing_portion_handling(self):
        adapter = VLLMClientAdapter(base_url="http://mock-vllm:8000/v1")
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "items": [
                                {
                                    "canonical_id": "roti",
                                    "name": "Roti",
                                    "confidence": 0.95,
                                    "category": "breads_and_cereals",
                                }
                            ]
                        })
                    }
                }
            ]
        }
        with patch.object(adapter, "_post", return_value=mock_response):
            candidates = adapter.analyze_image("dummy_image", "Analyze")
            self.assertEqual(len(candidates), 1)
            self.assertEqual(adapter.last_raw_response, mock_response)
            self.assertEqual(candidates[0].canonical_id, "roti")
            self.assertIsNone(candidates[0].estimated_grams)
            self.assertIsNone(candidates[0].quantity_confidence)

    def test_vllm_does_not_invent_missing_confidence(self):
        adapter = VLLMClientAdapter(base_url="http://mock-vllm:8000/v1")
        mock_response = {
            "choices": [{
               "message": {
                   "content": json.dumps({
                       "items": [{
                           "canonical_id": "roti",
                           "name": "Roti",
                           "estimated_grams": 80,
                       }]
                   })
               }
            }]
        }
        with patch.object(adapter, "_post", return_value=mock_response):
            with self.assertRaisesRegex(ModelAdapterError, "missing its required confidence"):
               adapter.analyze_image("dummy_image", "Analyze")

        mock_response["choices"][0]["message"]["content"] = json.dumps({
            "items": [{
               "canonical_id": "roti",
               "name": "Roti",
               "confidence": 0.9,
               "estimated_grams": 80,
            }]
        })
        with patch.object(adapter, "_post", return_value=mock_response):
            candidate = adapter.analyze_image("dummy_image", "Analyze")[0]
        self.assertIsNone(candidate.quantity_confidence)

    def test_vllm_rejects_malformed_items_and_portions(self):
        adapter = VLLMClientAdapter(base_url="http://mock-vllm:8000/v1")
        for content in (
            json.dumps({"items": "not-a-list"}),
            json.dumps({"items": [{"canonical_id": "roti", "confidence": 0.9, "estimated_grams": -1}]}),
        ):
            response = {"choices": [{"message": {"content": content}}]}
            with self.subTest(content=content), patch.object(adapter, "_post", return_value=response):
                with self.assertRaises(ModelAdapterError):
                    adapter.analyze_image("dummy_image", "Analyze")


class TestDatasetAndCollator(unittest.TestCase):
    """Test dataset loading and batch collation."""

    def test_training_schedule_accounts_for_partial_accumulation(self):
        from ml.training.train_lora_indian import (
            accumulation_window_size,
            optimizer_steps_per_epoch,
        )

        self.assertEqual(optimizer_steps_per_epoch(5, 2), 3)
        self.assertEqual(optimizer_steps_per_epoch(4, 2), 2)
        self.assertEqual(accumulation_window_size(4, 5, 2), 1)
        self.assertEqual(accumulation_window_size(3, 5, 2), 2)
        with self.assertRaises(ValueError):
            optimizer_steps_per_epoch(5, 0)

    def test_manifest_items_generate_real_masks_and_resolve_images(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = create_synthetic_manifest(directory)
            dataset = IndianFoodDataset(
                manifest_path=manifest_path,
                image_root=Path(directory),
                require_images=True,
                require_annotations=True,
            )

            sample = dataset[0]
            self.assertTrue(Path(sample["image_path"]).is_file())
            self.assertEqual(len(sample["masks"]), len(sample["items"]))
            self.assertTrue(all(mask.any() for mask in sample["masks"]))
            self.assertEqual(sample["nutrition"]["calories_kcal"], 1074.6)

            batch = IndianFoodDataCollator(dry_run=True)([sample])
            self.assertEqual(batch["masks_list"][0].shape, (len(sample["items"]), 1024, 1024))
            self.assertEqual(batch["label_list"][0].shape, (1024, 1024))

    def test_collator_dictionary_structure(self):
        collator = IndianFoodDataCollator(max_length=64, dry_run=True)
        sample_batch = [
            {
                "id": "s1",
                "conversations": [{"from": "human", "value": "Identify this"}],
                "items": [{"canonical_id": "roti", "estimated_grams": 80.0}],
                "nutrition": {"total": {"calories_kcal": 210.0}},
            }
        ]
        batch = collator(sample_batch)
        self.assertEqual(batch["batch_size"], 1)
        self.assertIn("ids", batch)
        self.assertIn("mass_gt_list", batch)
        self.assertIn("total_calorie_gt_list", batch)
        self.assertEqual(batch["mass_gt_list"][0], [80.0])

    def test_train_script_cpu_dry_run(self):
        from ml.training.train_lora_indian import run_cpu_dry_run
        import argparse
        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = create_synthetic_manifest(directory)
            args = argparse.Namespace(
                train_manifest=str(manifest_path),
                val_manifest=str(manifest_path),
                batch_size=2,
            )
            success = run_cpu_dry_run(args)
            self.assertTrue(success)

    def test_train_script_cpu_dry_run_without_torch(self):
        from ml.datasets import indian_food_dataset
        from ml.training import train_lora_indian

        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = create_synthetic_manifest(directory)
            args = [
                "--train_manifest",
                str(manifest_path),
                "--val_manifest",
                str(manifest_path),
                "--dry_run_cpu",
            ]
            with patch.dict("sys.modules", {"torch": None}):
                with patch.object(indian_food_dataset, "TORCH_AVAILABLE", False):
                    with patch.object(train_lora_indian, "TORCH_AVAILABLE", False):
                        result = train_lora_indian.main_cli(args)

            self.assertEqual(result, 0)


class TestFastAPIEndpoints(unittest.TestCase):
    """Test REST API route handlers directly with schema validation."""

    def test_health_endpoint(self):
        from backend.main import health
        res = health()
        self.assertEqual(res["status"], "healthy")
        self.assertEqual(res["service"], "Nutrify")

    def test_analyze_endpoint(self):
        from backend.main import analyze
        from nutrify.schemas import AnalyzeRequest
        valid_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        req = AnalyzeRequest(image_base64=valid_b64, model_mode="mock", prompt="Identify meal")
        res = analyze(req)
        self.assertEqual(res.model_mode, "mock")
        self.assertEqual(len(res.items), 4)
        self.assertGreater(res.nutrition.total.calories_kcal, 500)

    def test_correct_endpoint(self):
        from backend.main import correct
        from nutrify.schemas import CorrectionItem, CorrectionRequest
        req = CorrectionRequest(
            items=[
                CorrectionItem(canonical_id="masala_dosa", quantity_grams=180.0),
                CorrectionItem(canonical_id="sambar", quantity_grams=150.0),
            ]
        )
        res = correct(req)
        self.assertGreater(res.total.calories_kcal, 300)
        self.assertEqual(len(res.items), 2)

    def test_taxonomy_endpoints(self):
        from backend.main import list_categories, list_taxonomy_foods
        foods = list_taxonomy_foods()
        self.assertGreaterEqual(len(foods), 70)
        cats = list_categories()
        self.assertIn("breads_and_cereals", cats)

    def test_nutrition_lookup_endpoint(self):
        from backend.main import lookup_nutrition
        res = lookup_nutrition("dal_tadka")
        self.assertEqual(res["canonical_id"], "dal_tadka")
        self.assertEqual(res["ifct_code"], "IFCT-B021")
        self.assertEqual(res["per_100g"]["calories_kcal"], 118.0)

    def test_rag_retrieve_endpoint(self):
        from backend.main import rag_retrieve
        from nutrify.schemas import RAGQueryRequest
        req = RAGQueryRequest(query="butter chicken", level="knowledge", top_k=1)
        res = rag_retrieve(req)
        self.assertTrue(len(res.results) > 0)
        self.assertEqual(res.results[0].canonical_id, "butter_chicken")

    def test_models_status_endpoint(self):
        from backend.main import model_status
        res = model_status()
        self.assertIn("mock", res.available_adapters)


class TestDatasetFormatting(unittest.TestCase):
    """Test annotation conversion to Nutrify conversation format."""

    def test_format_conversation_and_seg_tokens(self):
        dishes = [
            {"name": "Dal Tadka", "grams": 180.0},
            {"name": "Steamed Basmati Rice", "grams": 150.0},
        ]
        sample = format_indian_meal_annotation("thali.jpg", dishes, conversation_type="stage1_multitask")
        self.assertEqual(sample["image"], "thali.jpg")
        self.assertEqual(len(sample["conversations"]), 2)
        gpt_text = sample["conversations"][1]["value"]
        self.assertIn("[SEG1]", gpt_text)
        self.assertIn("[SEG2]", gpt_text)
        self.assertIn("Dal Tadka", gpt_text)
        self.assertIn("Steamed Basmati Rice", gpt_text)
        self.assertGreater(sample["nutrition_totals"]["calories_kcal"], 300)

    def test_dataset_splitting(self):
        mock_samples = [{"id": f"s_{i}"} for i in range(100)]
        train, val, test = split_dataset_manifest(mock_samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(test), 10)
        self.assertTrue(all(sample["split"] == "train" for sample in train))
        self.assertTrue(all(sample["split"] == "validation" for sample in val))
        self.assertTrue(all(sample["split"] == "test" for sample in test))

        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.json"
            val_path = Path(directory) / "validation.json"
            train_path.write_text(json.dumps(train[:1]), encoding="utf-8")
            val_path.write_text(json.dumps(val[:1]), encoding="utf-8")
            self.assertEqual(validate_manifest_pair(train_path, val_path), 0)

            val_path.write_text(
                json.dumps([{**val[0], "id": train[0]["id"]}]),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate_manifest_pair(train_path, val_path), 1)

            val_path.write_text(
                json.dumps([{**val[0], "split": "train"}]),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate_manifest_pair(train_path, val_path), 1)


if __name__ == "__main__":
    unittest.main()
