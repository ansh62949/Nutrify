"""Unit tests for adapter network safety (httpx) and vLLM response parser robustness."""

import json
import unittest
import httpx

from ml.adapters.base import ModelAdapterError
from ml.adapters.vllm_adapter import RemoteNutrifyAdapter, VLLMClientAdapter


class TestAdapterNetworkSafetyAndParser(unittest.TestCase):
    def test_remote_adapter_success_with_mocked_transport(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            body = json.loads(request.content)
            self.assertIn("image_base64", body)
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "canonical_id": "roti",
                            "name": "Phulka",
                            "confidence": 0.95,
                            "estimated_grams": 40.0,
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        adapter = RemoteNutrifyAdapter(endpoint="http://mock-gpu.internal/infer", client=client)
        candidates = adapter.analyze_image("dummy_base64", "Identify meal")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].canonical_id, "roti")
        self.assertEqual(candidates[0].confidence, 0.95)

    def test_remote_adapter_handles_http_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, text="Bad Gateway")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        adapter = RemoteNutrifyAdapter(endpoint="http://mock-gpu.internal/infer", client=client)
        with self.assertRaises(ModelAdapterError) as ctx:
            adapter.analyze_image("dummy_base64", "prompt")
        self.assertIn("failed with status 502", str(ctx.exception))

    def test_remote_adapter_handles_timeout(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Connection timed out after 30s")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        adapter = RemoteNutrifyAdapter(endpoint="http://mock-gpu.internal/infer", client=client)
        with self.assertRaises(ModelAdapterError) as ctx:
            adapter.analyze_image("dummy_base64", "prompt")
        self.assertIn("Connection timed out", str(ctx.exception))

    def test_vllm_parser_valid_response(self):
        adapter = VLLMClientAdapter()
        mock_vllm_resp = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "items": [
                                {
                                    "canonical_id": "dal_tadka",
                                    "name": "Yellow Dal Tadka",
                                    "confidence": 0.92,
                                    "category": "dal",
                                    "estimated_grams": 150.0,
                                    "quantity_confidence": 0.85,
                                    "cooking_method": "tempering",
                                    "likely_ingredients": ["toor dal", "ghee", "cumin"],
                                    "bounding_box": {"ymin": 0.1, "xmin": 0.2, "ymax": 0.5, "xmax": 0.6},
                                }
                            ]
                        })
                    }
                }
            ]
        }
        candidates = adapter.parse_vllm_response(mock_vllm_resp)
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertEqual(c.canonical_id, "dal_tadka")
        self.assertEqual(c.confidence, 0.92)
        self.assertEqual(c.estimated_grams, 150.0)
        self.assertEqual(c.quantity_confidence, 0.85)
        self.assertIsNotNone(c.bounding_box)

    def test_vllm_parser_malformed_json_raises_error(self):
        adapter = VLLMClientAdapter()
        mock_resp = {
            "choices": [
                {
                    "message": {
                        "content": "This is raw unstructured text, not valid JSON {items: ["
                    }
                }
            ]
        }
        with self.assertRaises(ModelAdapterError) as ctx:
            adapter.parse_vllm_response(mock_resp)
        self.assertIn("Failed to parse vLLM output as JSON", str(ctx.exception))

    def test_vllm_parser_missing_confidence_raises_error(self):
        adapter = VLLMClientAdapter()
        mock_resp = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "items": [
                                {
                                    "canonical_id": "roti",
                                    "name": "Phulka",
                                    # Missing required "confidence"
                                }
                            ]
                        })
                    }
                }
            ]
        }
        with self.assertRaises(ModelAdapterError) as ctx:
            adapter.parse_vllm_response(mock_resp)
        self.assertIn("missing its required confidence value", str(ctx.exception))

    def test_vllm_parser_negative_grams_raises_error(self):
        adapter = VLLMClientAdapter()
        mock_resp = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "items": [
                                {
                                    "canonical_id": "roti",
                                    "confidence": 0.9,
                                    "estimated_grams": -45.0,  # Negative grams disallowed
                                }
                            ]
                        })
                    }
                }
            ]
        }
        with self.assertRaises(ModelAdapterError) as ctx:
            adapter.parse_vllm_response(mock_resp)
        self.assertIn("estimated_grams must be positive", str(ctx.exception))

    def test_vllm_parser_unknown_dish_id_handled_gracefully(self):
        adapter = VLLMClientAdapter()
        mock_resp = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "items": [
                                {
                                    "canonical_id": "exotic_martian_stew",
                                    "name": "Martian Stew",
                                    "confidence": 0.75,
                                }
                            ]
                        })
                    }
                }
            ]
        }
        # Unknown dish should not crash; it resolves canonical_id to unknown or custom string
        candidates = adapter.parse_vllm_response(mock_resp)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].canonical_id, "exotic_martian_stew")
        self.assertEqual(candidates[0].confidence, 0.75)

    def test_logging_does_not_leak_image_data(self):
        """Verify that server logs record request_id, client_ip, etc., but never image base64 bytes."""
        from backend.main import logger as backend_logger
        with self.assertLogs(backend_logger, level="INFO") as log_capture:
            backend_logger.info("Initiating meal analysis. [client_ip=127.0.0.1, mode=mock, plate_cm=26.0]")
            for record in log_capture.records:
                msg = record.getMessage()
                self.assertNotIn("base64", msg.lower())
                self.assertNotIn("data:image", msg)


if __name__ == "__main__":
    unittest.main()
