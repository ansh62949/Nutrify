"""vLLM Model Serving Configuration, Launcher & Benchmark for Qwen2.5-VL.

Architecture & Serving Compatibility Analysis:
1. Qwen2.5-VL-7B-Instruct:
   - Natively supported in vLLM (v0.6.5+) with PagedAttention and Vision Transformers.
   - Provides high-throughput OpenAI-compatible vision chat completions endpoint (/v1/chat/completions).
   - Supports Guided Decoding (JSON schema enforcement) via outlines/xgrammar.
   - Memory footprint: ~15.5 GB in bf16, ~8.2 GB with AWQ/GPTQ 4-bit quantization.
   - Ideal for cloud serving on a single NVIDIA L4 (24GB) or A100 (40GB/80GB).

2. LISA-7B / Nutrify:
   - Employs a custom hybrid architecture: LLaVA LLM + custom text_hidden_fcs (LLM hidden dim -> 256)
     + SAM ViT-H prompt encoder & mask decoder + 5 regression heads for nutrition.
   - vLLM's standard serving engine CANNOT directly execute SAM mask decoders or custom regression heads.
   - Recommended Architecture: Run Qwen2.5-VL on vLLM for vision-language recognition, and keep
     SAM / SAM 2 mask generation in an independent modular micro-service or pipeline step.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
from urllib import error, request


# Minimal 1x1 test JPEG image encoded as base64
TINY_TEST_IMAGE_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////"
    "////////////////////////////////////////////////////wgALCAABAAEBAREA/8QA"
    "FRABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)


def generate_vllm_launch_command(
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    port: int = 8000,
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 4096,
    quantization: Optional[str] = None,
    tensor_parallel_size: int = 1,
) -> List[str]:
    """Generates the command to launch vLLM vision server."""
    cmd = [
        "vllm", "serve", model_name,
        "--port", str(port),
        "--host", "0.0.0.0",
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-model-len", str(max_model_len),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--trust-remote-code",
        "--enforce-eager",  # Eager mode saves memory for multi-modal vision inputs
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])
    return cmd


def _request_headers() -> Dict[str, str]:
    headers = {"User-Agent": "Nutrify-Serving"}
    api_key = os.getenv("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def check_vllm_health(base_url: str = "http://localhost:8000/v1") -> Dict[str, Any]:
    """Checks the health and active models of a vLLM server."""
    endpoint = f"{base_url.rstrip('/')}/models"
    req = request.Request(
        endpoint,
        headers=_request_headers(),
        method="GET",
    )
    try:
        with request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id") for m in data.get("data", [])]
            return {"status": "HEALTHY", "active_models": models}
    except Exception as exc:
        return {"status": "UNREACHABLE", "error": str(exc), "endpoint": endpoint}


def benchmark_vllm_endpoint(
    endpoint: str = "http://localhost:8000/v1/chat/completions",
    num_requests: int = 5,
    request_type: str = "multimodal_image",
) -> Dict[str, Any]:
    """Benchmarks latency and throughput of a running vLLM vision endpoint.

    Distinguishes:
    - multimodal_image: Full image URL + text query request.
    - text_only: Text-only prompt request.
    - mock: Simulated test loop for CPU local verification.
    """
    print(f"\n--- vLLM Serving Benchmark [{request_type.upper()}] ---")
    print(f"Target Endpoint: {endpoint}")
    print(f"Total Requests: {num_requests}")

    if request_type == "mock":
        print("[NOTICE] Running MOCK benchmark simulation for local testing on 8GB CPU.")
        latencies = [42.1, 45.3, 44.8, 48.2, 43.6]
        avg = sum(latencies) / len(latencies)
        return {
            "mode": "MOCK_SIMULATION",
            "request_type": "mock",
            "endpoint": endpoint,
            "num_requests": len(latencies),
            "avg_latency_ms": round(avg, 2),
            "p50_latency_ms": 44.8,
            "p95_latency_ms": 48.2,
            "status": "SIMULATED",
        }

    # Construct request message content based on request_type
    if request_type == "multimodal_image":
        content: List[Dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{TINY_TEST_IMAGE_B64}"},
            },
            {
                "type": "text",
                "text": "Identify all visible Indian dishes in this image and return JSON format.",
            },
        ]
    else:
        content = [
            {
                "type": "text",
                "text": "Identify this Indian dish: Dal Tadka and Roti with Steamed Rice.",
            }
        ]

    test_payload = json.dumps({
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 128,
        "temperature": 0.0,
    }).encode("utf-8")

    latencies = []
    for i in range(num_requests):
        t0 = time.perf_counter()
        req = request.Request(
            endpoint,
            data=test_payload,
            headers={"Content-Type": "application/json", **_request_headers()},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed)
            print(f"  Request {i+1}/{num_requests}: {elapsed:.1f} ms")
        except Exception as exc:
            print(f"[ERROR] Request {i+1} failed: {exc}")

    if not latencies:
        return {
            "mode": "REAL_SERVER",
            "request_type": request_type,
            "error": "All benchmark requests failed. Is vLLM serving running on the specified endpoint?",
            "status": "FAILED",
        }

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]
    avg = sum(latencies) / len(latencies)

    results = {
        "mode": "REAL_SERVER",
        "request_type": request_type,
        "endpoint": endpoint,
        "num_requests": len(latencies),
        "avg_latency_ms": round(avg, 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "status": "PASSED",
    }
    print("\nBenchmark Results:")
    print(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="vLLM Serving Manager for Nutrify")
    parser.add_argument("--action", choices=["launch_cmd", "benchmark", "health"], default="launch_cmd")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--quantization", type=str, default=None, choices=[None, "awq", "gptq"])
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000/v1/chat/completions")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--num_requests", type=int, default=5)
    parser.add_argument("--request_type", choices=["multimodal_image", "text_only", "mock"], default="multimodal_image")
    args = parser.parse_args()

    if args.action == "launch_cmd":
        cmd = generate_vllm_launch_command(
            model_name=args.model,
            port=args.port,
            quantization=args.quantization,
        )
        print("Generated vLLM Launch Command:")
        print(" ".join(cmd))
        print("\nDeployment Notes:")
        print("1. Run this command inside a cloud GPU instance (e.g. RunPod / Lambda / GCP / Colab).")
        print("2. Ensure vllm >= 0.6.5 is installed: pip install vllm")
        print("3. Point Nutrify backend to this server by setting MODEL_MODE=vllm and REMOTE_URL=http://<ip>:8000/v1")
    elif args.action == "health":
        health = check_vllm_health(base_url=args.base_url)
        print(json.dumps(health, indent=2))
    elif args.action == "benchmark":
        benchmark_vllm_endpoint(
            endpoint=args.endpoint,
            num_requests=args.num_requests,
            request_type=args.request_type,
        )


if __name__ == "__main__":
    main()
