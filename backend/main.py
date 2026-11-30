"""FastAPI Application Backend for Nutrify.

Provides RESTful endpoints for:
- Multimodal meal photo analysis (/analyze)
- Interactive human-in-the-loop portion and identity corrections (/correct)
- Canonical Indian food taxonomy and category discovery (/taxonomy/foods)
- Deterministic IFCT 2017 nutrition composition lookups (/nutrition/lookup/{canonical_id})
- Multi-level culinary knowledge and nutrition RAG retrieval (/rag/retrieve)
- Model adapter and hardware status monitoring (/models/status)
"""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import os
import socket
import time
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from ml.adapters import ModelAdapterError, ModelNotConfiguredError
from nutrify.pipeline import MealAnalysisPipeline
from nutrify.schemas import (
    AnalyzeRequest,
    CorrectionRequest,
    MealAnalysis,
    MealNutrition,
    ModelStatusResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from nutrify.taxonomy import INDIAN_FOOD_TAXONOMY, get_categories, resolve_food

logger = logging.getLogger("nutrify.backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = FastAPI(
    title="Nutrify API",
    description="Nutrify: Multimodal Indian Food Understanding & Nutrition Intelligence System",
    version="2.0.0",
)

# -----------------------------------------------------------------------------
# Configuration Constants
# -----------------------------------------------------------------------------
MAX_IMAGE_BASE64_CHARS = 15_000_000  # ~15MB base64 payload limit
MAX_IMAGE_BYTES = 15 * 1024 * 1024   # 15MB binary limit
MAX_IMAGE_DIMENSION = 4096           # Max width or height in pixels
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

# Supported Vision-Language Adapter modes that implement the .analyze() contract
SUPPORTED_ANALYZE_MODES = {"mock", "remote", "vllm", "lisa", "local_pytorch"}
REJECTED_MODES = {
    "clip": "CLIP is an embedding adapter (features/retrieval only), not a vision-language analyzer.",
    "sam": "SAM ViT-H is a pure segmentation adapter, not a vision-language analyzer.",
    "sam_vith": "SAM ViT-H is a pure segmentation adapter, not a vision-language analyzer.",
    "sam2": "SAM 2 is a pure segmentation adapter, not a vision-language analyzer.",
    "sam_2": "SAM 2 is a pure segmentation adapter, not a vision-language analyzer.",
    "embedding": "Embedding adapters do not support meal photo analysis.",
}

# -----------------------------------------------------------------------------
# CORS Configuration
# -----------------------------------------------------------------------------
cors_origins_raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
ALLOWED_CORS_ORIGINS = [orig.strip() for orig in cors_origins_raw.split(",") if orig.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Simple In-Memory Rate Limiting
# Note: In-memory rate limiting protects local and development servers.
# Production deployments MUST front this service with a real API Gateway
# (e.g. Nginx, Cloudflare, Envoy, or AWS API Gateway).
# -----------------------------------------------------------------------------
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
RATE_LIMIT_WINDOW = 60.0
_client_timestamps: Dict[str, List[float]] = defaultdict(list)


def enforce_rate_limit(client_host: str) -> None:
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW
    active = [t for t in _client_timestamps[client_host] if t > cutoff]
    if len(active) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait before submitting more analysis requests.",
        )
    active.append(now)
    _client_timestamps[client_host] = active


# -----------------------------------------------------------------------------
# Global Exception Handler (No raw stack trace leaks to client)
# -----------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = str(uuid.uuid4())
    logger.exception("Unhandled server exception occurred. [request_id=%s] path=%s", request_id, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


pipeline = MealAnalysisPipeline()


# -----------------------------------------------------------------------------
# SSRF-Protected Image Fetching
# -----------------------------------------------------------------------------
def validate_and_fetch_image_url(url_str: str) -> str:
    """Safely fetch an external image URL ensuring no SSRF into internal networks.

    Strict rules:
    - Scheme must be HTTPS.
    - Hostname cannot be localhost or local domains.
    - Resolved IP cannot be loopback, private (RFC 1918), link-local, or reserved.
    - Response size cap: 15MB.
    - Timeout: 5.0 seconds.
    """
    parsed = urlparse(url_str)
    if parsed.scheme.lower() != "https":
        raise HTTPException(
            status_code=400,
            detail="SSRF Protection: Only secure 'https://' image URLs are permitted.",
        )

    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(status_code=400, detail="Invalid image URL: missing hostname.")

    hostname_lower = hostname.lower()
    if hostname_lower in {"localhost", "127.0.0.1", "::1"} or hostname_lower.endswith(".local"):
        raise HTTPException(
            status_code=400,
            detail=f"Blocked address: Access to local host '{hostname}' is disallowed.",
        )

    # Resolve IP addresses and check each
    try:
        addr_info = socket.getaddrinfo(hostname, 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Cannot resolve hostname '{hostname}': {exc}") from exc

    for item in addr_info:
        ip_str = item[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                raise HTTPException(
                    status_code=400,
                    detail=f"Blocked address: Access to private or loopback IP range ({ip_str}) is prohibited.",
                )
        except ValueError:
            pass

    # Fetch with streaming size limit and timeout
    try:
        with httpx.Client(timeout=5.0, follow_redirects=False) as client:
            resp = client.get(url_str)
            if resp.status_code >= 300 and resp.status_code < 400:
                raise HTTPException(status_code=400, detail="Redirects are disallowed for image URLs.")
            if resp.status_code != 200:
                raise HTTPException(status_code=400, detail=f"Remote image URL returned status {resp.status_code}.")

            content = resp.content
            if len(content) > MAX_IMAGE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Payload too large: Remote image exceeds the {MAX_IMAGE_BYTES // (1024*1024)}MB limit.",
                )
            return base64.b64encode(content).decode("ascii")
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=408, detail=f"Timeout fetching remote image: {exc}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch remote image: {exc}") from exc


def validate_image_base64_payload(raw_b64: str) -> None:
    """Validate base64 string decoding, MIME format (JPEG, PNG, WEBP), and pixel dimensions."""
    if len(raw_b64) > MAX_IMAGE_BASE64_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Payload too large: image exceeds the {MAX_IMAGE_BASE64_CHARS // 1_000_000}MB limit.",
        )

    # Strip data URL header if present
    b64_clean = raw_b64
    if "," in raw_b64 and ";base64," in raw_b64:
        b64_clean = raw_b64.split(";base64,", 1)[1]

    try:
        img_bytes = base64.b64decode(b64_clean, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from exc

    try:
        with Image.open(io.BytesIO(img_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format '{fmt}'. Allowed formats: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}.",
                )
            if img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=415,
                    detail=f"Image dimensions ({img.width}x{img.height}) exceed maximum allowed {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} pixels.",
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Corrupt or unreadable image bytes: {exc}") from exc


# -----------------------------------------------------------------------------
# REST Endpoints
# -----------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Nutrify",
        "mode": os.getenv("MODEL_MODE", "mock"),
    }


@app.post("/analyze", response_model=MealAnalysis)
def analyze(request: AnalyzeRequest, raw_request: Request = None) -> MealAnalysis:
    """Analyze a meal photograph: recognition, segmentation, portion estimation, nutrition."""
    client_ip = "127.0.0.1"
    if raw_request is not None and raw_request.client is not None:
        client_ip = raw_request.client.host
    enforce_rate_limit(client_ip)

    if not request.image_base64 and not request.image_url:
        raise HTTPException(
            status_code=400,
            detail="A meal image is required. Provide either 'image_base64' or an https 'image_url'.",
        )

    # Validate mode
    mode = (request.model_mode or os.getenv("MODEL_MODE", "mock")).strip().lower()
    if mode in REJECTED_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Mode '{mode}' cannot be used for /analyze. {REJECTED_MODES[mode]} Supported modes: {', '.join(sorted(SUPPORTED_ANALYZE_MODES))}.",
        )
    if mode not in SUPPORTED_ANALYZE_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model_mode '{mode}'. Supported modes: {', '.join(sorted(SUPPORTED_ANALYZE_MODES))}.",
        )

    # Process image: base64 or safe https URL
    effective_b64: str
    if request.image_url:
        effective_b64 = validate_and_fetch_image_url(request.image_url)
    else:
        effective_b64 = request.image_base64  # type: ignore[assignment]

    validate_image_base64_payload(effective_b64)

    # Security: Client CANNOT control remote_url directly. Read from environment.
    configured_remote_url: Optional[str] = None
    if mode == "vllm":
        configured_remote_url = os.getenv("QWEN_VLLM_BASE_URL", "http://localhost:8000/v1")
    elif mode == "remote":
        configured_remote_url = os.getenv("REMOTE_MODEL_URL")
        if not configured_remote_url:
            raise HTTPException(
                status_code=503,
                detail="Model not configured: REMOTE_MODEL_URL environment variable is not set.",
            )

    logger.info(
        "Initiating meal analysis. [client_ip=%s, mode=%s, plate_cm=%s]",
        client_ip,
        mode,
        request.plate_diameter_cm,
    )

    try:
        return pipeline.analyze(
            image=effective_b64,
            prompt=request.prompt,
            mode=mode,
            remote_url=configured_remote_url,
            plate_diameter_cm=request.plate_diameter_cm,
        )
    except ModelNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=f"Model not configured: {exc}") from exc
    except (ValueError, ModelAdapterError) as exc:
        raise HTTPException(status_code=502, detail=f"Inference error: {exc}") from exc
    except Exception as exc:
        request_id = str(uuid.uuid4())
        logger.exception("Analysis pipeline unexpected failure [request_id=%s]: %s", request_id, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error during analysis. Request ID: {request_id}",
        ) from exc


@app.post("/correct", response_model=MealNutrition)
def correct(request: CorrectionRequest) -> MealNutrition:
    """Interactive correction endpoint: recalculate deterministic nutrition after user edits."""
    if not request.items:
        raise HTTPException(status_code=400, detail="Correction request must contain at least one item.")
    try:
        return pipeline.recalculate_with_corrections(request)
    except Exception as exc:
        request_id = str(uuid.uuid4())
        logger.exception("Correction recalculation error [request_id=%s]: %s", request_id, exc)
        raise HTTPException(status_code=500, detail=f"Internal server error. Request ID: {request_id}") from exc


@app.get("/taxonomy/foods")
def list_taxonomy_foods(
    category: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query canonical Indian dishes from the taxonomy."""
    results = []
    for food in INDIAN_FOOD_TAXONOMY:
        if category and food.category.casefold() != category.casefold():
            continue
        if q:
            match = resolve_food(q)
            if match and match.canonical_id != food.canonical_id:
                continue
        results.append({
            "canonical_id": food.canonical_id,
            "english_name": food.english_name,
            "hindi_name": food.hindi_name,
            "regional_names": list(food.regional_names),
            "category": food.category,
            "cooking_method": food.cooking_method,
            "typical_serving_g": food.typical_serving_g,
            "density_g_per_cm3": food.density_g_per_cm3,
            "ifct_code": food.ifct_code,
            "dietary_type": food.dietary_type,
        })
    return results


@app.get("/taxonomy/categories")
def list_categories() -> List[str]:
    """List all categories supported in the Indian food taxonomy."""
    return get_categories()


@app.get("/nutrition/lookup/{canonical_id}")
def lookup_nutrition(canonical_id: str) -> Dict[str, Any]:
    """Look up stored IFCT-mapped nutrient composition per 100g."""
    record = pipeline.nutrition_calculator.get_record(canonical_id)
    if record is None:
        food_def = resolve_food(canonical_id)
        if food_def:
            record = pipeline.nutrition_calculator.get_record(food_def.canonical_id)

    if record is None:
        raise HTTPException(status_code=404, detail=f"No IFCT nutrition record found for '{canonical_id}'.")

    code_verified = getattr(record, "code_verified", False)
    return {
        "canonical_id": record.canonical_id,
        "ifct_code": record.ifct_code,
        "code_verified": code_verified,
        "code_status": "verified official code" if code_verified else "unverified code",
        "name": record.name,
        "source": record.source,
        "source_version": record.source_version,
        "verification_status": record.verification_status,
        "per_100g": {
            "calories_kcal": record.calories_kcal,
            "protein_g": record.protein_g,
            "carbohydrates_g": record.carbohydrates_g,
            "fat_g": record.fat_g,
            "fiber_g": record.fiber_g,
        },
        "notes": list(record.notes),
    }


@app.post("/rag/retrieve", response_model=RAGQueryResponse)
def rag_retrieve(query_req: RAGQueryRequest) -> RAGQueryResponse:
    """Execute 4-level knowledge retrieval over Indian culinary knowledge and IFCT nutrition."""
    level = query_req.level or "all"
    top_k = query_req.top_k or 3

    if level == "identity":
        results = pipeline.rag_engine.retrieve_level_1_identity(query_req.query, top_k=top_k)
    elif level == "recipe":
        results = pipeline.rag_engine.retrieve_level_2_recipe(query_req.query, top_k=top_k)
    elif level == "nutrition":
        results = pipeline.rag_engine.retrieve_level_3_nutrition(query_req.query, top_k=top_k)
    elif level == "knowledge":
        results = pipeline.rag_engine.retrieve_level_4_knowledge(query_req.query, top_k=top_k)
    else:
        results = pipeline.rag_engine.query_all_levels(query_req.query, top_k=top_k)

    return RAGQueryResponse(query=query_req.query, results=results)


@app.get("/models/status", response_model=ModelStatusResponse)
def model_status() -> ModelStatusResponse:
    """Check active model adapter, GPU availability, and VRAM."""
    gpu_available = False
    free_gb, total_gb = None, None
    try:
        import torch  # type: ignore[import-untyped]
    except ImportError:
        torch = None

    if torch is not None:
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            free_b, total_b = torch.cuda.mem_get_info()
            free_gb = round(free_b / (1024**3), 2)
            total_gb = round(total_b / (1024**3), 2)

    return ModelStatusResponse(
        available_adapters=["mock", "remote", "vllm", "lisa"],
        active_adapter=os.getenv("MODEL_MODE", "mock"),
        is_gpu_available=gpu_available,
        vram_free_gb=free_gb,
        vram_total_gb=total_gb,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
