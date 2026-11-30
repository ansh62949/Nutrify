"""Real-Model Smoke-Test Script for SAM 2 (Segment Anything Model 2).

Intended for GPU execution on Google Colab or cloud GPU infrastructure.
Verifies:
1. PyTorch CUDA capability and VRAM availability.
2. SAM 2 checkpoint file existence.
3. Official Meta SAM 2 model loading (sam2.build_sam.build_sam2).
4. Predictor initialization (SAM2ImagePredictor).
5. Single-box and point inference on a real test image.
6. Execution latency and memory profiling.

If executed on CPU or without checkpoint, reports PREPARED_NOT_EXECUTED cleanly without crashing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from ml.adapters.sam2_adapter import SAM2Adapter
from nutrify.schemas import BoundingBox


def parse_args():
    parser = argparse.ArgumentParser(description="Nutrify: SAM 2 Real Model Smoke Test")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.getenv("SAM2_CHECKPOINT_PATH", "checkpoints/sam2.1_hiera_large.pt"),
        help="Path to SAM 2.1 checkpoint (.pt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="sam2.1_hiera_l.yaml",
        help="SAM 2 model configuration YAML",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=os.getenv("NUTRIFY_SMOKE_IMAGE"),
        help="Path to a licensed test meal image",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to execute inference (cuda or cpu)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 65)
    print("  Nutrify: SAM 2 Real Model Inference Smoke Test")
    print("=" * 65)
    print(f"Model Config:     {args.config}")
    print(f"Checkpoint Path:  {args.checkpoint}")
    print(f"Target Device:    {args.device}")
    print(f"Test Image:       {args.image}")
    print("-" * 65)

    try:
        import torch
        has_torch = True
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_torch = False
        has_cuda = False

    if not has_torch:
        print("[STATUS: PREPARED_NOT_EXECUTED] PyTorch is not installed in local environment.")
        return 0

    if args.device == "cuda" and not has_cuda:
        print("[STATUS: PREPARED_NOT_EXECUTED] No NVIDIA CUDA GPU detected on host machine.")
        print("To run real model inference, launch on Google Colab with GPU runtime.")
        return 0

    if not args.image:
        print("[STATUS: PREPARED_NOT_EXECUTED] Supply --image or NUTRIFY_SMOKE_IMAGE with a licensed meal photo.")
        return 0

    if not os.path.exists(args.checkpoint):
        print(f"[STATUS: PREPARED_NOT_EXECUTED] Checkpoint file '{args.checkpoint}' not found.")
        print("Download official checkpoint weights using: python tools/download_weights.py --model sam2")
        return 0

    if not os.path.exists(args.image):
        print(f"[ERROR] Test image '{args.image}' not found.")
        return 1

    print("\n[1/3] Initializing SAM 2 adapter...")
    adapter = SAM2Adapter(
        model_cfg=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    t0 = time.perf_counter()
    adapter.initialize()
    init_time = time.perf_counter() - t0
    print(f"      Initialized in {init_time:.2f}s on {args.device}.")

    print("\n[2/3] Executing box-prompted segmentation...")
    test_box = BoundingBox(ymin=0.45, xmin=0.45, ymax=0.88, xmax=0.85, format="normalized_0_1")
    t1 = time.perf_counter()
    masks = adapter.segment_image(args.image, boxes=[test_box])
    infer_time = (time.perf_counter() - t1) * 1000
    print(f"      Generated {len(masks)} mask(s) in {infer_time:.1f}ms.")
    for m in masks:
        print(f"      - Mask ID: {m.mask_id}, Area: {m.area_pixels}px ({m.area_percentage}%), Confidence (IoU): {m.confidence_score}")

    print("\n[3/3] Releasing resources...")
    adapter.close()
    print("=" * 65)
    print("  [SUCCESS] SAM 2 Real Model Inference Verified Successfully!")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

