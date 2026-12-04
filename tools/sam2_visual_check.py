"""Run SAM 2 on six fixed-seed images and save mask overlays for a visual check.

Inputs: the thumbnail zip, labels.csv, a SAM 2.1 checkpoint (see --checkpoint).
Outputs: two PNG grids in artifacts/ (gitignored: they contain third-party photos) and
results/sam2_visual_check.json with settings and timing only.
It proves SAM 2 loads and runs here. There are no ground-truth masks, so it reports NO
IoU or accuracy. If SAM 2 cannot be loaded the script exits without writing a result.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools._dish_data import load_labels, open_image, write_json_result


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([0, 120, 255])).astype(np.uint8)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--labels", default="results/labels.csv")
    parser.add_argument("--checkpoint", default="checkpoints/sam2.1_hiera_large.pt")
    parser.add_argument(
        "--config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="use the same config name that worked in notebook 04",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="2 images instead of 6, separate output file")
    args = parser.parse_args()
    run_started = time.perf_counter()
    for path, description in ((args.zip, "image archive"), (args.labels, "labels CSV")):
        if not Path(path).is_file():
            print(f"Missing {description}: {path}")
            return 2
    labels = load_labels(args.labels)
    if not labels:
        print(f"No usable labels found in {args.labels}")
        return 2

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ml.adapters.base import ModelNotConfiguredError
    from ml.adapters.sam2_adapter import SAM2Adapter

    adapter = SAM2Adapter(model_cfg=args.config, checkpoint_path=args.checkpoint)
    try:
        adapter.initialize()
    except ModelNotConfiguredError as error:
        print(f"SAM 2 not available, no result written: {error}")
        return 2
    predictor = adapter._predictor  # the adapter's loaded SAM2ImagePredictor

    rows = random.Random(args.seed).sample(labels, k=min(2 if args.smoke else 6, len(labels)))
    start = time.perf_counter()
    shown = {"point": [], "box": []}
    used, area = [], []
    for row in rows:
        image = open_image(args.zip, row["path"])
        if image is None:
            continue
        rgb = np.array(image)
        h, w = rgb.shape[:2]
        predictor.set_image(rgb)
        masks, _, _ = predictor.predict(
            point_coords=np.array([[w / 2, h / 2]]), point_labels=np.array([1]), multimask_output=False
        )
        point_mask = masks[0].astype(bool)
        masks, _, _ = predictor.predict(box=np.array([0.1 * w, 0.1 * h, 0.9 * w, 0.9 * h]), multimask_output=False)
        box_mask = masks[0].astype(bool)
        shown["point"].append((row["canonical_id"], overlay(rgb, point_mask)))
        shown["box"].append((row["canonical_id"], overlay(rgb, box_mask)))
        used.append(row["canonical_id"])
        area.append(
            {
                "point_mask_area_fraction": round(float(point_mask.mean()), 3),
                "box_mask_area_fraction": round(float(box_mask.mean()), 3),
            }
        )
    runtime = time.perf_counter() - start
    if not used:
        print("No readable images; no result written.")
        return 2

    Path("artifacts").mkdir(exist_ok=True)
    for kind, name in (("point", "sam2_check.png"), ("box", "sam2_box_check.png")):
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (label, img) in zip(axes.flat, shown[kind]):
            ax.imshow(img)
            ax.set_title(label)
        fig.tight_layout()
        fig.savefig(f"artifacts/{name}", dpi=100)
        plt.close(fig)

    result = {
        "model": "sam2.1_hiera_large",
        "config": args.config,
        "checkpoint_file": Path(args.checkpoint).name,
        "prompts": {"point": "fixed centre point", "box": "fixed centre box, 10% to 90% of width and height"},
        "images": used,
        "n_images": len(used),
        "mask_area_fractions": area,
        "runtime_seconds": round(runtime, 2),
        "seed": args.seed,
        "note": "visual smoke test, no ground-truth masks, no IoU reported; judge the PNGs by eye",
    }
    result["smoke"] = args.smoke
    write_json_result(result, "results/sam2_visual_check.json", "results/sam2_visual_smoke.json")
    print(json.dumps(result, indent=2))
    import torch

    memory = (
        f" | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if torch.cuda.is_available() else ""
    )
    print(
        f"Run summary: n_train=0 n_test={len(used)} split=fixed-seed visual sample "
        f"seed={args.seed} elapsed={time.perf_counter() - run_started:.1f}s{memory}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
