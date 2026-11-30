"""Comprehensive validation and security tests for POST /analyze in backend.main."""

import base64
import io
import unittest
from unittest.mock import patch
from PIL import Image

from fastapi import HTTPException
from backend.main import (
    MAX_IMAGE_BASE64_CHARS,
    analyze,
    enforce_rate_limit,
    validate_and_fetch_image_url,
    validate_image_base64_payload,
)
from nutrify.schemas import AnalyzeRequest

TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def make_test_image_b64(fmt: str = "PNG", size: tuple = (10, 10)) -> str:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color="red")
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestAnalyzeValidationAndSecurity(unittest.TestCase):
    def test_valid_mock_analyze_success(self):
        req = AnalyzeRequest(image_base64=TINY_PNG_B64, model_mode="mock")
        res = analyze(req)
        self.assertEqual(res.model_mode, "mock")
        self.assertGreater(len(res.items), 0)

    def test_rejected_modes_return_400(self):
        rejected = ["clip", "sam", "sam_vith", "sam2"]
        for mode in rejected:
            req = AnalyzeRequest(image_base64=TINY_PNG_B64, model_mode=mode)
            with self.assertRaises(HTTPException) as ctx:
                analyze(req)
            self.assertEqual(ctx.exception.status_code, 400, f"Expected 400 for mode={mode}")
            self.assertIn("cannot be used for /analyze", ctx.exception.detail)

    def test_unsupported_arbitrary_mode_returns_400(self):
        req = AnalyzeRequest(image_base64=TINY_PNG_B64, model_mode="unsupported_xyz")
        with self.assertRaises(HTTPException) as ctx:
            analyze(req)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Unsupported model_mode", ctx.exception.detail)

    def test_payload_too_large_returns_413(self):
        oversized_b64 = "A" * (MAX_IMAGE_BASE64_CHARS + 10)
        with self.assertRaises(HTTPException) as ctx:
            validate_image_base64_payload(oversized_b64)
        self.assertEqual(ctx.exception.status_code, 413)

    def test_invalid_base64_returns_400(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_image_base64_payload("Not$Base64$Data!")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Invalid base64", ctx.exception.detail)

    def test_unsupported_image_format_returns_415(self):
        gif_b64 = make_test_image_b64(fmt="GIF")
        with self.assertRaises(HTTPException) as ctx:
            validate_image_base64_payload(gif_b64)
        self.assertEqual(ctx.exception.status_code, 415)
        self.assertIn("Unsupported image format", ctx.exception.detail)

    def test_excessive_dimensions_return_415(self):
        # Mock Image.open to return excessive dimensions without allocating huge memory
        with patch("PIL.Image.open") as mock_open:
            mock_img = mock_open.return_value.__enter__.return_value
            mock_img.format = "PNG"
            mock_img.width = 5000
            mock_img.height = 5000
            with self.assertRaises(HTTPException) as ctx:
                validate_image_base64_payload(TINY_PNG_B64)
            self.assertEqual(ctx.exception.status_code, 415)
            self.assertIn("exceed maximum allowed", ctx.exception.detail)

    def test_ssrf_blocked_non_https(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_and_fetch_image_url("http://example.com/test.jpg")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Only secure 'https://'", ctx.exception.detail)

    def test_ssrf_blocked_localhost(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_and_fetch_image_url("https://localhost/test.jpg")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Blocked address", ctx.exception.detail)

    def test_ssrf_blocked_loopback_ip(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_and_fetch_image_url("https://127.0.0.1/test.jpg")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Blocked address", ctx.exception.detail)

    def test_ssrf_blocked_link_local_cloud_metadata(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_and_fetch_image_url("https://169.254.169.254/latest/meta-data")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Blocked address", ctx.exception.detail)

    def test_ssrf_blocked_private_ip_10_x(self):
        with self.assertRaises(HTTPException) as ctx:
            validate_and_fetch_image_url("https://10.0.0.1/internal.png")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Blocked address", ctx.exception.detail)

    def test_rate_limiting_enforcement(self):
        test_ip = "192.0.2.1"
        # Trigger requests up to limit
        from backend.main import RATE_LIMIT_REQUESTS
        for _ in range(RATE_LIMIT_REQUESTS):
            enforce_rate_limit(test_ip)
        # Next request must raise 429
        with self.assertRaises(HTTPException) as ctx:
            enforce_rate_limit(test_ip)
        self.assertEqual(ctx.exception.status_code, 429)


if __name__ == "__main__":
    unittest.main()
