"""Unit tests for backend.services.vision_service."""
import unittest
from unittest.mock import MagicMock
from backend.services.vision_service import VisionService

TINY_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


class TestVisionService(unittest.TestCase):
    def test_analyze_delegates_to_pipeline_with_correct_signature(self):
        service = VisionService()
        mock_pipeline = MagicMock()
        service.pipeline = mock_pipeline
        mock_pipeline.analyze.return_value = {"status": "ok"}

        result = service.analyze(
            image=TINY_PNG,
            prompt="Analyze this Indian thali",
            mode="mock",
            remote_url=None,
            plate_diameter_cm=26.0,
        )

        mock_pipeline.analyze.assert_called_once_with(
            image=TINY_PNG,
            prompt="Analyze this Indian thali",
            mode="mock",
            remote_url=None,
            plate_diameter_cm=26.0,
        )
        self.assertEqual(result, {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
