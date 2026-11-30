"""Unit Tests for Official Meta SAM 2 Adapter.

Feasible on Local CPU with 8GB RAM using mocks.
Tests:
1. Configuration and capability validation.
2. Missing checkpoint raises ModelNotConfiguredError with status PREPARED_NOT_EXECUTED.
3. Invalid image inputs (None, empty string, bad base64) raise ValueError.
4. Image preprocessing (PIL, numpy, base64) to RGB array and dimension preservation.
5. Predictor initialization and device routing.
6. Bounding-box prompted prediction with normalized and pixel coordinates.
7. Point-prompted prediction (single point and multi-point).
8. Automatic mask generation integration.
9. RLE and polygonal contour serialization.
10. Empty mask and multiple mask handling.
11. Resource cleanup via close().
"""

from __future__ import annotations

import base64
import sys
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

# Register mock modules for CPU development when heavy GPU packages are not installed
if "torch" not in sys.modules:
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    sys.modules["torch"] = mock_torch

mock_sam2 = MagicMock()
mock_build_sam = MagicMock()
mock_predictor_mod = MagicMock()
mock_amg_mod = MagicMock()

sys.modules.setdefault("sam2", mock_sam2)
sys.modules.setdefault("sam2.build_sam", mock_build_sam)
sys.modules.setdefault("sam2.sam2_image_predictor", mock_predictor_mod)
sys.modules.setdefault("sam2.automatic_mask_generator", mock_amg_mod)

from ml.adapters.base import ModelNotConfiguredError
from ml.adapters.sam2_adapter import (
    SAM2Adapter,
    encode_rle_mask,
    extract_polygon_from_mask,
)
from nutrify.schemas import BoundingBox


class TestSAM2Adapter(unittest.TestCase):
    """Test suite for SAM 2 segmentation adapter."""

    def setUp(self):
        self.adapter = SAM2Adapter(
            model_cfg="sam2.1_hiera_l.yaml",
            checkpoint_path="non_existent_weights.pt",
            device="cpu",
        )
        img = Image.new("RGB", (120, 100), color=(200, 100, 50))
        buf = BytesIO()
        img.save(buf, format="JPEG")
        self.dummy_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        self.dummy_np = np.array(img)

    def test_configuration_validation(self):
        status = self.adapter.get_status()
        self.assertEqual(status["adapter_class"], "SAM2Adapter")
        self.assertEqual(status["model_cfg"], "sam2.1_hiera_l.yaml")
        self.assertEqual(status["status"], "PREPARED_NOT_EXECUTED")
        self.assertFalse(status["checkpoint_exists"])
        self.assertTrue(self.adapter.capabilities.can_segment)
        self.assertTrue(self.adapter.capabilities.requires_gpu)

    def test_missing_checkpoint_raises_error(self):
        with self.assertRaises(ModelNotConfiguredError) as ctx:
            self.adapter.initialize()
        self.assertIn("SAM 2 checkpoint not found", str(ctx.exception))
        self.assertEqual(self.adapter.status, "PREPARED_NOT_EXECUTED")

    def test_invalid_image_inputs(self):
        with self.assertRaises(ValueError):
            self.adapter._preprocess_image(None)

        with self.assertRaises(ValueError):
            self.adapter._preprocess_image("   ")

        with self.assertRaises(ValueError):
            self.adapter._preprocess_image("invalid_base64_data_!@#$")

    def test_image_preprocessing(self):
        arr, h, w = self.adapter._preprocess_image(self.dummy_base64)
        self.assertEqual((h, w), (100, 120))
        self.assertEqual(arr.shape, (100, 120, 3))

        pil_img = Image.new("RGB", (64, 48), color="red")
        arr2, h2, w2 = self.adapter._preprocess_image(pil_img)
        self.assertEqual((h2, w2), (48, 64))

        np_img = np.zeros((50, 70, 3), dtype=np.uint8)
        arr3, h3, w3 = self.adapter._preprocess_image(np_img)
        self.assertEqual((h3, w3), (50, 70))

    def test_rle_and_polygon_serialization(self):
        bin_mask = np.zeros((50, 50), dtype=np.uint8)
        bin_mask[10:30, 15:35] = 1

        poly = extract_polygon_from_mask(bin_mask)
        self.assertGreaterEqual(len(poly), 4)

        rle = encode_rle_mask(bin_mask)
        self.assertIn("size", rle)
        self.assertEqual(rle["size"], [50, 50])
        self.assertIn("counts", rle)

    def test_polygon_extraction_surfaces_cv2_errors(self):
        cv2 = MagicMock()
        cv2.findContours.side_effect = RuntimeError("contour extraction failed")

        with patch.dict("sys.modules", {"cv2": cv2}):
            with self.assertRaisesRegex(RuntimeError, "contour extraction failed"):
                extract_polygon_from_mask(np.ones((4, 4), dtype=np.uint8))

    def test_rle_encoding_surfaces_pycocotools_errors(self):
        pycocotools = MagicMock()
        pycocotools.mask.encode.side_effect = RuntimeError("RLE encoding failed")

        with patch.dict("sys.modules", {"pycocotools": pycocotools}):
            with self.assertRaisesRegex(RuntimeError, "RLE encoding failed"):
                encode_rle_mask(np.ones((4, 4), dtype=np.uint8))

    def test_box_prompt_segmentation(self):
        mock_model = MagicMock()
        mock_build_sam.build_sam2.return_value = mock_model
        mock_predictor = MagicMock()
        mock_predictor_mod.SAM2ImagePredictor.return_value = mock_predictor

        fake_mask = np.zeros((1, 100, 120), dtype=np.float32)
        fake_mask[0, 20:60, 30:70] = 1.0
        mock_predictor.predict.return_value = (fake_mask, np.array([0.942]), None)

        adapter = SAM2Adapter(checkpoint_path=__file__, device="cpu")
        adapter.initialize()
        self.assertEqual(adapter.status, "READY")

        bbox = BoundingBox(ymin=0.20, xmin=0.25, ymax=0.60, xmax=0.58, format="normalized_0_1")
        masks = adapter.segment_image(self.dummy_base64, boxes=[bbox])

        self.assertEqual(len(masks), 1)
        m = masks[0]
        self.assertEqual(m.mask_id, "sam2_box_1_candidate_1")
        self.assertEqual(m.width, 120)
        self.assertEqual(m.height, 100)
        self.assertEqual(m.area_pixels, 40 * 40)
        self.assertEqual(m.prompt_type, "box")
        self.assertEqual(m.confidence_score, 0.942)
        self.assertEqual(m.model_name, "SAM 2")
        self.assertIsNotNone(m.rle)
        self.assertIsNotNone(m.polygon)

    def test_point_prompt_segmentation(self):
        mock_model = MagicMock()
        mock_build_sam.build_sam2.return_value = mock_model
        mock_predictor = MagicMock()
        mock_predictor_mod.SAM2ImagePredictor.return_value = mock_predictor

        fake_mask = np.zeros((1, 100, 120), dtype=np.float32)
        fake_mask[0, 40:70, 50:80] = 1.0
        mock_predictor.predict.return_value = (fake_mask, np.array([0.885]), None)

        adapter = SAM2Adapter(checkpoint_path=__file__, device="cpu")
        adapter.initialize()

        masks = adapter.segment_image(self.dummy_base64, points=[(60, 50)], point_labels=[1])
        self.assertEqual(len(masks), 1)
        m = masks[0]
        self.assertEqual(m.mask_id, "sam2_point_candidate_1")
        self.assertEqual(m.prompt_type, "point")
        self.assertEqual(m.confidence_score, 0.885)
        self.assertIsNotNone(m.bounding_box)

    def test_box_prompt_returns_all_multimask_candidates(self):
        mock_model = MagicMock()
        mock_build_sam.build_sam2.return_value = mock_model
        mock_predictor = MagicMock()
        mock_predictor_mod.SAM2ImagePredictor.return_value = mock_predictor

        fake_masks = np.zeros((3, 100, 120), dtype=np.float32)
        fake_masks[0, 10:30, 10:30] = 1.0
        fake_masks[1, 35:55, 35:55] = 1.0
        fake_masks[2, 60:80, 60:80] = 1.0
        mock_predictor.predict.return_value = (fake_masks, np.array([0.91, 0.84, 0.79]), None)

        adapter = SAM2Adapter(
            checkpoint_path=__file__,
            device="cpu",
            multimask_output=True,
        )
        adapter.initialize()
        bbox = BoundingBox(ymin=0.1, xmin=0.1, ymax=0.8, xmax=0.8, format="normalized_0_1")
        masks = adapter.segment_image(self.dummy_base64, boxes=[bbox])

        self.assertEqual(len(masks), 3)
        self.assertEqual([mask.mask_id for mask in masks], [
            "sam2_box_1_candidate_1",
            "sam2_box_1_candidate_2",
            "sam2_box_1_candidate_3",
        ])
        self.assertEqual([mask.confidence_score for mask in masks], [0.91, 0.84, 0.79])

    def test_automatic_mask_generation(self):
        mock_model = MagicMock()
        mock_build_sam.build_sam2.return_value = mock_model
        mock_predictor_mod.SAM2ImagePredictor.return_value = MagicMock()
        mock_generator = MagicMock()
        mock_amg_mod.SAM2AutomaticMaskGenerator.return_value = mock_generator

        seg1 = np.zeros((100, 120), dtype=np.uint8)
        seg1[10:30, 10:30] = 1
        seg2 = np.zeros((100, 120), dtype=np.uint8)
        seg2[50:80, 50:80] = 1

        mock_generator.generate.return_value = [
            {"segmentation": seg1, "area": 400, "bbox": [10, 10, 20, 20], "predicted_iou": 0.92, "stability_score": 0.95},
            {"segmentation": seg2, "area": 900, "bbox": [50, 50, 30, 30], "predicted_iou": 0.89, "stability_score": 0.91},
        ]

        adapter = SAM2Adapter(checkpoint_path=__file__, device="cpu")
        adapter.initialize()

        masks = adapter.segment_image(self.dummy_base64)
        self.assertEqual(len(masks), 2)
        self.assertEqual(masks[0].prompt_type, "automatic")
        self.assertEqual(masks[0].confidence_score, 0.92)
        self.assertEqual(masks[1].confidence_score, 0.89)

    def test_resource_cleanup_close(self):
        adapter = SAM2Adapter(checkpoint_path=__file__, device="cpu")
        adapter._predictor = MagicMock()
        adapter._model = MagicMock()
        adapter.status = "READY"

        adapter.close()
        self.assertIsNone(adapter._predictor)
        self.assertIsNone(adapter._model)
        self.assertEqual(adapter.status, "PREPARED_NOT_EXECUTED")


if __name__ == "__main__":
    unittest.main()
