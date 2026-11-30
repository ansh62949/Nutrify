"""Modular Multimodal Model Inference Adapters for Nutrify.

Provides unified abstract contracts and production-ready adapters for:
1. MockNutrifyAdapter: High-fidelity, deterministic local testing without GPU/checkpoints.
2. NutrifyLisaAdapter: Baseline Nutrify (LISA-7B + SAM ViT-H + CLIP ViT-L/14) research architecture.
3. VLLMClientAdapter: High-throughput OpenAI-compatible vLLM serving client for Qwen2.5-VL.
4. RemoteNutrifyAdapter: REST client for dedicated GPU microservice instances.
5. CLIPEmbeddingAdapter: Zero-shot visual classification and image-text retrieval (CLIP ViT-L/14).
6. SAMViTHAdapter: Real Segment Anything ViT-H integration for multi-mask generation.
7. SAM2Adapter: Full Meta SAM 2 (Segment Anything Model 2) integration.

Strict Policy:
- Never load large model checkpoints automatically on application startup.
- If checkpoints or GPU resources are missing, raise ModelNotConfiguredError with explicit status PREPARED_NOT_EXECUTED.
- Never assign arbitrary default portions when a model does not predict one (explicit null/None).
- Zero fake inference when configured for production.
"""

from __future__ import annotations

from typing import Optional, Union

from .base import (
    AdapterCapability,
    BaseAdapter,
    EmbeddingAdapter,
    ModelAdapterError,
    ModelNotConfiguredError,
    SegmentationAdapter,
    VisionLanguageAdapter,
)
from .clip_adapter import CLIPEmbeddingAdapter
from .lisa_adapter import NutrifyLisaAdapter, FoodLMMLisaAdapter, parse_lisa_generated_food_text
from .mock_adapter import MockNutrifyAdapter, MockFoodLMMAdapter
from .sam2_adapter import SAM2Adapter, encode_rle_mask, extract_polygon_from_mask
from .sam_adapter import SAMViTHAdapter
from .vllm_adapter import RemoteNutrifyAdapter, RemoteFoodLMMAdapter, VLLMClientAdapter

__all__ = [
    "AdapterCapability",
    "BaseAdapter",
    "VisionLanguageAdapter",
    "SegmentationAdapter",
    "EmbeddingAdapter",
    "ModelAdapterError",
    "ModelNotConfiguredError",
    "MockNutrifyAdapter",
    "MockFoodLMMAdapter",
    "RemoteNutrifyAdapter",
    "RemoteFoodLMMAdapter",
    "VLLMClientAdapter",
    "NutrifyLisaAdapter",
    "FoodLMMLisaAdapter",
    "CLIPEmbeddingAdapter",
    "SAMViTHAdapter",
    "SAM2Adapter",
    "build_adapter",
    "parse_lisa_generated_food_text",
    "extract_polygon_from_mask",
    "encode_rle_mask",
]


def build_adapter(
    mode: str,
    remote_url: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    sam_weights: Optional[str] = None,
    sam2_cfg: str = "sam2.1_hiera_l.yaml",
) -> Union[VisionLanguageAdapter, SegmentationAdapter, EmbeddingAdapter]:
    """Factory creating appropriate model adapter matching deployment mode."""
    mode_lower = mode.strip().lower()
    if mode_lower in ("mock", "cpu", "dry_run"):
        return MockNutrifyAdapter()
    if mode_lower in ("remote", "api"):
        if not remote_url:
            raise ModelAdapterError("remote_url parameter is required when mode='remote'")
        return RemoteNutrifyAdapter(endpoint=remote_url)
    if mode_lower in ("vllm", "qwen"):
        return VLLMClientAdapter(base_url=remote_url or "http://localhost:8000/v1")
    if mode_lower in ("lisa", "local_pytorch"):
        return NutrifyLisaAdapter(checkpoint_dir=checkpoint_dir, sam_weights=sam_weights)
    if mode_lower in ("clip", "embedding"):
        return CLIPEmbeddingAdapter()
    if mode_lower in ("sam", "sam_vith"):
        return SAMViTHAdapter(weights_path=sam_weights)
    if mode_lower in ("sam2", "sam_2"):
        return SAM2Adapter(model_cfg=sam2_cfg, checkpoint_path=sam_weights)

    raise ValueError(
        f"Unsupported adapter mode: '{mode}'. Supported modes: "
        f"['mock', 'remote', 'vllm', 'lisa', 'clip', 'sam', 'sam2']."
    )
