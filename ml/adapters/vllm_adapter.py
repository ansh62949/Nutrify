"""High-Throughput Serving & Remote Client Adapters for Nutrify.

Provides:
1. VLLMClientAdapter: OpenAI-compatible serving client for Qwen2.5-VL-7B-Instruct.
2. RemoteNutrifyAdapter: REST client for dedicated GPU microservice instances.

Strict Missing-Value Policy:
Never assigns an arbitrary default portion estimate when the model does not predict one.
Explicitly leaves estimated_grams=None and quantity_confidence=None.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

from nutrify.schemas import BoundingBox, RecognitionCandidate
from nutrify.taxonomy import resolve_food
from .base import AdapterCapability, ModelAdapterError, VisionLanguageAdapter

logger = logging.getLogger(__name__)


class RemoteNutrifyAdapter(VisionLanguageAdapter):
    """Client for a remote Nutrify GPU inference service."""

    capabilities = AdapterCapability(can_analyze=True, requires_gpu=False)

    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float = 30.0,
        client: Optional[httpx.Client] = None,
    ):
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.status = "READY"
        self._client = client

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(
            timeout=self.timeout_seconds,
            transport=httpx.HTTPTransport(retries=2),
        )

    def analyze_image(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        payload = {"image_base64": image, "prompt": prompt}
        headers = {"Content-Type": "application/json", "User-Agent": "Nutrify-India-Client"}

        client = self._get_client()
        should_close = self._client is None
        try:
            resp = client.post(self.endpoint, json=payload, headers=headers)
            if resp.status_code != 200:
                raise ModelAdapterError(
                    f"Remote inference request to '{self.endpoint}' failed with status {resp.status_code}: {resp.text[:200]}"
                )
            body = resp.json()
        except httpx.RequestError as exc:
            raise ModelAdapterError(f"Remote inference request to '{self.endpoint}' failed: {exc}") from exc
        except ValueError as exc:
            raise ModelAdapterError(f"Remote model returned non-JSON response: {exc}") from exc
        finally:
            if should_close:
                client.close()

        candidates = body.get("items")
        if not isinstance(candidates, list):
            raise ModelAdapterError("Remote response must contain an 'items' list.")

        try:
            results = []
            for item in candidates:
                if hasattr(RecognitionCandidate, "model_validate"):
                    results.append(RecognitionCandidate.model_validate(item))
                else:
                    results.append(RecognitionCandidate.parse_obj(item))
            return results
        except Exception as exc:
            raise ModelAdapterError(f"Invalid candidate data from remote model: {exc}") from exc

    def get_status(self) -> Dict[str, Any]:
        return {
            "adapter_class": "RemoteNutrifyAdapter",
            "status": self.status,
            "endpoint": self.endpoint,
        }


# Aliases for backward compatibility
RemoteFoodLMMAdapter = RemoteNutrifyAdapter


class VLLMClientAdapter(VisionLanguageAdapter):
    """Client for an OpenAI-compatible vLLM serving endpoint for Qwen2.5-VL-7B-Instruct."""

    capabilities = AdapterCapability(can_analyze=True, requires_gpu=False)

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout_seconds: float = 30.0,
        client: Optional[httpx.Client] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.status = "READY"
        self.last_raw_response: Optional[Dict[str, Any]] = None
        self._client = client

    def _auth_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("VLLM_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _get_client(self, timeout: Optional[float] = None) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(
            timeout=timeout or self.timeout_seconds,
            transport=httpx.HTTPTransport(retries=2),
        )

    def check_health(self) -> Dict[str, Any]:
        """Check whether the vLLM serving endpoint is reachable and responsive."""
        endpoint = f"{self.base_url}/models"
        client = self._get_client(timeout=5.0)
        should_close = self._client is None
        try:
            resp = client.get(endpoint, headers={**self._auth_headers(), "User-Agent": "Nutrify-India-Health"})
            if resp.status_code == 200:
                data = resp.json()
                return {"status": "ok", "models": [m.get("id") for m in data.get("data", [])]}
            return {"status": "unreachable", "error": f"HTTP {resp.status_code}", "endpoint": endpoint}
        except Exception as exc:
            return {"status": "unreachable", "error": str(exc), "endpoint": endpoint}
        finally:
            if should_close:
                client.close()

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        client = self._get_client()
        should_close = self._client is None
        try:
            resp = client.post(endpoint, json=payload, headers=self._auth_headers())
            if resp.status_code != 200:
                raise ModelAdapterError(f"vLLM server returned HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()
        except httpx.RequestError as exc:
            raise ModelAdapterError(f"vLLM server request to '{endpoint}' failed: {exc}") from exc
        except ValueError as exc:
            raise ModelAdapterError(f"vLLM server returned invalid JSON: {exc}") from exc
        finally:
            if should_close:
                client.close()

    def analyze_image(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        system_instruction = (
            "You are Nutrify-India, an expert multimodal Indian food intelligence system. "
            "Analyze the image and return ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "items": [\n'
            "    {\n"
            '      "canonical_id": "canonical dish id from Indian taxonomy (e.g. dal_tadka, steamed_rice, roti)",\n'
            '      "name": "English dish name",\n'
            '      "hindi_name": "Hindi name in Devanagari",\n'
            '      "confidence": float between 0 and 1,\n'
            '      "category": "dish category",\n'
            '      "estimated_grams": estimated portion weight in grams (or null if uncertain),\n'
            '      "quantity_confidence": float between 0 and 1 (or null if estimated_grams is null),\n'
            '      "cooking_method": "inferred cooking method",\n'
            '      "likely_ingredients": ["ingredient1", "ingredient2"],\n'
            '      "bounding_box": {"ymin": 0.0, "xmin": 0.0, "ymax": 1.0, "xmax": 1.0}\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image:
            image_url = image if image.startswith("http") else f"data:image/jpeg;base64,{image}"
            content.insert(0, {"type": "image_url", "image_url": {"url": image_url}})

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"},
        }

        endpoint = f"{self.base_url}/chat/completions"
        response_json = self._post(endpoint, payload)

        return self.parse_vllm_response(response_json)

    def parse_vllm_response(self, response_json: Dict[str, Any]) -> List[RecognitionCandidate]:
        """Parse structured candidates from an OpenAI/vLLM completion response."""
        self.last_raw_response = response_json
        try:
            choices = response_json.get("choices")
            if not choices or not isinstance(choices, list):
                raise ValueError("Response missing 'choices' list.")
            raw_text = choices[0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ModelAdapterError(f"Malformed vLLM completion response structure: {exc}") from exc

        try:
            parsed = json.loads(raw_text)
        except Exception as exc:
            raise ModelAdapterError(f"Failed to parse vLLM output as JSON: {exc}. Content was: {raw_text[:200]}") from exc

        candidates_raw = parsed.get("items")
        if not isinstance(candidates_raw, list):
            raise ModelAdapterError("Model response must contain an 'items' list.")

        results: List[RecognitionCandidate] = []
        for c in candidates_raw:
            if not isinstance(c, dict):
                raise ModelAdapterError("Each model response item must be an object.")

            raw_name = c.get("name") or c.get("canonical_id")
            if not raw_name:
                raise ModelAdapterError("Model response item must contain a name or canonical_id.")

            # Resolve to Indian food taxonomy
            resolved = resolve_food(c.get("canonical_id") or raw_name)
            cid = resolved.canonical_id if resolved else (c.get("canonical_id") or "unknown")
            c_name = resolved.english_name if resolved else str(raw_name)
            h_name = resolved.hindi_name if resolved else c.get("hindi_name")

            bbox_dict = c.get("bounding_box")
            bbox = None
            if bbox_dict and isinstance(bbox_dict, dict):
                try:
                    bbox = BoundingBox(**bbox_dict)
                except Exception:
                    bbox = None

            raw_grams = c.get("estimated_grams")
            raw_q_conf = c.get("quantity_confidence")

            est_grams: Optional[float] = None
            q_conf: Optional[float] = None
            portion_src: Optional[str] = None

            if raw_grams is not None:
                val = float(raw_grams)
                if val <= 0:
                    raise ModelAdapterError(f"Model-provided estimated_grams must be positive, got {val}.")
                est_grams = val
                q_conf = float(raw_q_conf) if raw_q_conf is not None else None
                portion_src = "model_predicted"
            elif raw_q_conf is not None:
                raise ModelAdapterError("quantity_confidence cannot be supplied when estimated_grams is null.")

            if "confidence" not in c or c["confidence"] is None:
                raise ModelAdapterError("Model response item is missing its required confidence value.")

            conf_val = float(c["confidence"])
            if conf_val < 0.0 or conf_val > 1.0:
                raise ModelAdapterError(f"Confidence value out of bounds [0, 1]: {conf_val}")

            results.append(
                RecognitionCandidate(
                    canonical_id=cid,
                    name=c_name,
                    hindi_name=h_name,
                    confidence=conf_val,
                    category=c.get("category") or (resolved.category if resolved else None),
                    estimated_grams=est_grams,
                    quantity_confidence=q_conf,
                    portion_source=portion_src,
                    cooking_method=c.get("cooking_method") or (resolved.cooking_method if resolved else None),
                    likely_ingredients=c.get("likely_ingredients") or [],
                    bounding_box=bbox,
                )
            )
        return results

    def get_status(self) -> Dict[str, Any]:
        health = self.check_health()
        return {
            "adapter_class": "VLLMClientAdapter",
            "base_url": self.base_url,
            "model_name": self.model_name,
            "status": self.status,
            "service_health": health,
        }
