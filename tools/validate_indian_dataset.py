"""Validate Indian Food Dataset Manifest against Indian Food Taxonomy & Nutrition Database.

Can be run locally on CPU to ensure all annotated dishes resolve to canonical IDs,
valid bounding boxes, positive portion weights, and matching IFCT nutrition records.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add repository root to python path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from nutrify.nutrition import NutritionCalculator
from nutrify.taxonomy import get_food_by_id, resolve_food


def _read_samples(manifest_path: Path, label: str) -> list[dict] | None:
    if not manifest_path.exists():
        print(f"[ERROR] {label} manifest file does not exist: {manifest_path}", file=sys.stderr)
        return None

    try:
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            data = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Cannot read {label} manifest {manifest_path}: {exc}", file=sys.stderr)
        return None

    samples = data if isinstance(data, list) else data.get("samples") if isinstance(data, dict) else None
    if not isinstance(samples, list) or not samples:
        print(f"[ERROR] Samples in {label} manifest must be a non-empty list.", file=sys.stderr)
        return None
    return samples


def _resolve_image(sample: dict, image_root: Path) -> Path | None:
    candidates = []
    image = sample.get("image")
    if isinstance(image, str) and image.strip():
        image_path = Path(image).expanduser()
        candidates.extend((image_path, repo_root / image_path, image_root / image_path))
    elif image is None:
        image_relpath = sample.get("image_relpath")
        if not isinstance(image_relpath, str) or not image_relpath.strip():
            return None
        relative_path = Path(image_relpath).expanduser()
        candidates.append(image_root / relative_path)

    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)


def validate_manifest(
    manifest_path: Path,
    *,
    image_root: Path | None = None,
    require_images: bool = False,
) -> int:
    samples = _read_samples(manifest_path, "Dataset")
    if samples is None:
        return 1

    calc = NutritionCalculator()
    errors = 0
    warnings = 0
    resolved_image_root = image_root or (repo_root / "data" / "indian_food" / "images")
    if not resolved_image_root.is_absolute():
        resolved_image_root = repo_root / resolved_image_root

    print(f"Validating manifest: {manifest_path.name} ({len(samples)} samples)...")

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            print(f"  [ERROR] Sample {idx}: expected an object.")
            errors += 1
            continue
        sample_id = sample.get("id", f"sample_{idx}")
        image = sample.get("image")
        image_relpath = sample.get("image_relpath")
        image_path = _resolve_image(sample, resolved_image_root)
        if image_path is None:
            message = (
                f"{sample_id}: image is not available"
                + (f" at {image_relpath!r}" if image_relpath else "; no image_relpath is recorded")
                + f" (image root: {resolved_image_root})."
            )
            if require_images or (image is not None and image_path is None):
                print(f"  [ERROR] {message}")
                errors += 1
            else:
                print(f"  [WARNING] {message}")
                warnings += 1
        else:
            if image is None:
                print(f"  [INFO] {sample_id}: resolved local image {image_path}")
            try:
                from PIL import Image

                with Image.open(image_path) as source_image:
                    source_image.verify()
            except (OSError, ValueError) as exc:
                print(f"  [ERROR] {sample_id}: unreadable image {image_path}: {exc}")
                errors += 1

        items = sample.get("items", [])
        if not items:
            print(f"  [WARNING] {sample_id}: No item annotations present.")
            warnings += 1

        for item in items:
            cid = item.get("canonical_id")
            name = item.get("name", "")
            grams = item.get("grams")

            if not cid:
                resolved = resolve_food(name)
                if not resolved:
                    print(f"  [ERROR] {sample_id}: Unresolvable dish '{name}'.")
                    errors += 1
                else:
                    cid = resolved.canonical_id

            food_def = get_food_by_id(cid)
            if not food_def:
                print(f"  [ERROR] {sample_id}: Unknown canonical_id '{cid}'.")
                errors += 1

            if grams is None or grams <= 0:
                print(f"  [ERROR] {sample_id} - {cid}: Invalid grams '{grams}'.")
                errors += 1

            # Validate IFCT nutrition availability
            record = calc.get_record(cid)
            if not record:
                print(f"  [WARNING] {sample_id} - {cid}: No IFCT nutrition record found.")
                warnings += 1

            bbox = item.get("bbox")
            if bbox:
                if len(bbox) != 4 or not (0.0 <= bbox[0] <= bbox[2] <= 1.0) or not (0.0 <= bbox[1] <= bbox[3] <= 1.0):
                    print(f"  [ERROR] {sample_id} - {cid}: Malformed normalized bounding box {bbox}.")
                    errors += 1

    print("-" * 50)
    print(f"Validation complete: {errors} errors, {warnings} warnings across {len(samples)} samples.")
    return 1 if errors > 0 else 0


def validate_manifest_pair(train_path: Path, validation_path: Path) -> int:
    train_samples = _read_samples(train_path, "Training")
    validation_samples = _read_samples(validation_path, "Validation")
    if train_samples is None or validation_samples is None:
        return 1

    errors = 0
    split_ids = {"train": set(), "validation": set()}
    for label, expected_split, samples in (
        ("Training", "train", train_samples),
        ("Validation", "validation", validation_samples),
    ):
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                print(f"[ERROR] {label} sample {index}: expected an object.")
                errors += 1
                continue
            sample_id = sample.get("id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                print(f"[ERROR] {label} sample {index}: missing a non-empty id.")
                errors += 1
                continue
            if sample_id in split_ids[expected_split]:
                print(f"[ERROR] {label} manifest contains duplicate sample id {sample_id!r}.")
                errors += 1
            split_ids[expected_split].add(sample_id)
            if sample.get("split") != expected_split:
                print(
                    f"[ERROR] {label} sample {sample_id!r} must have split "
                    f"{expected_split!r}; got {sample.get('split')!r}."
                )
                errors += 1

    overlap = split_ids["train"] & split_ids["validation"]
    if overlap:
        print(f"[ERROR] Train and validation manifests share sample IDs: {sorted(overlap)}.")
        errors += 1

    print(
        "Split manifest check: "
        f"{len(split_ids['train'])} train IDs, {len(split_ids['validation'])} "
        f"validation IDs, {len(overlap)} overlaps, {errors} errors."
    )
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Nutrify Indian food manifests.")
    parser.add_argument("manifest", type=Path, nargs="?", help="Path to one manifest JSON")
    parser.add_argument("--manifest", dest="manifest_option", type=Path, help="Path to one manifest JSON")
    parser.add_argument("--train-manifest", type=Path, help="Training split manifest")
    parser.add_argument("--val-manifest", type=Path, help="Validation split manifest")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=repo_root / "data" / "indian_food" / "images",
        help="Root directory used to resolve image_relpath entries",
    )
    parser.add_argument(
        "--require-images",
        action="store_true",
        help="Fail when any referenced image is unavailable",
    )
    args = parser.parse_args()
    manifest_path = args.manifest_option or args.manifest

    if bool(args.train_manifest) != bool(args.val_manifest):
        parser.error("--train-manifest and --val-manifest must be provided together.")

    status = 0
    if args.train_manifest and args.val_manifest:
        status |= validate_manifest_pair(args.train_manifest, args.val_manifest)
        status |= validate_manifest(
            args.train_manifest,
            image_root=args.image_root,
            require_images=args.require_images,
        )
        status |= validate_manifest(
            args.val_manifest,
            image_root=args.image_root,
            require_images=args.require_images,
        )
    else:
        status |= validate_manifest(
            manifest_path or (repo_root / "data" / "indian_food" / "sample_manifest.json"),
            image_root=args.image_root,
            require_images=args.require_images,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())

