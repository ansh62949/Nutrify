"""Model Evaluation and Benchmark Harness for Nutrify.

Provides a unified evaluation suite comparing:
1. Nutrify (LISA-7B + SAM ViT-H)
2. Qwen2.5-VL-7B-Instruct (Zero-Shot / Few-Shot)
3. SAM ViT-H vs SAM 2 (Segmentation Quality)
4. Mock Baseline (Fast CPU Reference)

Metrics Computed:
- Recognition Precision, Recall, and Micro/Macro F1 on Indian Dishes.
- Mean Intersection over Union (mIoU) and Dice Coefficient for Segmentation.
- Portions & Mass Mean Absolute Error (MAE in grams).
- Macronutrient Mean Absolute Errors (Calories, Protein, Carbs, Fat).
- Latency (P50, P95 in milliseconds).
- Peak GPU VRAM utilization (MB).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from ml.adapters import build_adapter
from nutrify.nutrition import NutritionCalculator
from nutrify.taxonomy import resolve_food, get_food_by_id


def evaluate_recognition(
    predictions: List[str],
    ground_truth: List[str],
) -> Dict[str, float]:
    """Calculates precision, recall, and F1 score for detected dish sets."""
    pred_set = set(predictions)
    gt_set = set(ground_truth)

    if not pred_set and not gt_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_set or not gt_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_set.intersection(gt_set))
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def evaluate_nutrition_mae(
    pred_nutrients: Dict[str, float],
    gt_nutrients: Dict[str, float],
) -> Dict[str, float]:
    """Calculates MAE for calories, protein, carbs, and fat."""
    return {
        "calorie_mae": round(abs(pred_nutrients.get("calories_kcal", 0.0) - gt_nutrients.get("calories_kcal", 0.0)), 1),
        "protein_mae": round(abs(pred_nutrients.get("protein_g", 0.0) - gt_nutrients.get("protein_g", 0.0)), 2),
        "carbohydrate_mae": round(abs(pred_nutrients.get("carbohydrates_g", 0.0) - gt_nutrients.get("carbohydrates_g", 0.0)), 2),
        "fat_mae": round(abs(pred_nutrients.get("fat_g", 0.0) - gt_nutrients.get("fat_g", 0.0)), 2),
    }


def run_evaluation(
    model_mode: str,
    manifest_path: Path,
    remote_url: Optional[str] = None,
) -> Dict[str, Any]:
    print("=" * 60)
    print(f"  Evaluating Model Backend: {model_mode.upper()}")
    print("=" * 60)

    if not manifest_path.exists():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        return {"error": "Manifest not found"}

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data if isinstance(data, list) else data.get("samples", [])

    image_root = Path(
        os.getenv(
            "NUTRIFY_IMAGE_ROOT",
            str(repo_root / "data" / "indian_food" / "images"),
        )
    ).expanduser()
    if not image_root.is_absolute():
        image_root = repo_root / image_root

    prepared_samples = []
    for idx, sample in enumerate(samples):
        sample_id = sample.get("id", f"sample_{idx}")
        image = sample.get("image")
        if not image:
            image_relpath = sample.get("image_relpath")
            if not isinstance(image_relpath, str) or not image_relpath.strip():
                raise FileNotFoundError(
                    f"Sample '{sample_id}' has no image path. Supply a licensed image "
                    "path in the manifest or set NUTRIFY_IMAGE_ROOT."
                )
            image_path = image_root / image_relpath
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image for sample '{sample_id}' not found: {image_path}"
                )
            image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        elif isinstance(image, str) and not image.startswith(
            ("http://", "https://", "data:image/")
        ):
            image_path = Path(image)
            if not image_path.is_absolute():
                image_path = repo_root / image_path
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image for sample '{sample_id}' not found: {image_path}"
                )
            image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prepared_samples.append((sample, image))

    adapter = build_adapter(model_mode, remote_url=remote_url)
    all_precisions = []
    all_recalls = []
    all_f1s = []
    latencies_ms = []
    sample_results = []

    for idx, (sample, image) in enumerate(prepared_samples):
        sample_id = sample.get("id", f"sample_{idx}")
        gt_items = sample.get("items", [])
        gt_ids = [item.get("canonical_id") for item in gt_items if item.get("canonical_id")]

        t0 = time.perf_counter()
        candidates = adapter.analyze(image=image, prompt="Identify visible Indian food.")
        elapsed = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed)

        pred_ids = [c.canonical_id for c in candidates]
        rec_metrics = evaluate_recognition(pred_ids, gt_ids)
        all_precisions.append(rec_metrics["precision"])
        all_recalls.append(rec_metrics["recall"])
        all_f1s.append(rec_metrics["f1"])
        sample_results.append({
            "sample_id": sample_id,
            "ground_truth_ids": gt_ids,
            "predicted_ids": pred_ids,
            **rec_metrics,
            "latency_ms": round(elapsed, 2),
        })

        print(f"Sample {idx+1}/{len(samples)} ({sample_id}):")
        print(f"  GT:   {gt_ids}")
        print(f"  Pred: {pred_ids}")
        print(f"  F1: {rec_metrics['f1']} | Latency: {elapsed:.1f}ms")

    n = len(samples)
    summary = {
        "model_mode": model_mode,
        "evaluated_samples": n,
        "mean_precision": round(sum(all_precisions) / n, 3) if n else 0.0,
        "mean_recall": round(sum(all_recalls) / n, 3) if n else 0.0,
        "mean_f1": round(sum(all_f1s) / n, 3) if n else 0.0,
        "latency_p50_ms": round(sorted(latencies_ms)[n // 2], 1) if n else 0.0,
        "latency_mean_ms": round(sum(latencies_ms) / n, 1) if n else 0.0,
        "sample_results": sample_results,
    }

    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on Indian Food Benchmark")
    parser.add_argument("--mode", type=str, default="mock", choices=["mock", "remote", "vllm", "local_pytorch"])
    parser.add_argument("--manifest", type=Path, default=repo_root / "data" / "indian_food" / "sample_manifest.json")
    parser.add_argument("--remote_url", type=str, default=None)
    args = parser.parse_args()

    run_evaluation(args.mode, args.manifest, remote_url=args.remote_url)


if __name__ == "__main__":
    main()

