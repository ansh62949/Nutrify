#!/usr/bin/env python3
"""
Nutrify Dataset Preparation Script.
Prepares, validates, and splits Indian food datasets for training and evaluation.
"""
import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))



def _resolve_sample_image(sample: dict, images_dir: Path) -> Path | None:
    candidates = []
    image = sample.get("image")
    if isinstance(image, str) and image.strip():
        image_path = Path(image).expanduser()
        candidates.extend((image_path, _PROJECT_ROOT / image_path, images_dir / image_path))

    elif sample.get("image") is None:
        image_relpath = sample.get("image_relpath")
        if not isinstance(image_relpath, str) or not image_relpath.strip():
            return None
        candidates.append(images_dir / image_relpath)

    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)


def prepare_dataset(
    manifest_path: Path,
    images_dir: Path,
    output_dir: Path,
    val_split: float = 0.2,
    random_seed: int = 42
) -> None:
    print(f"Preparing dataset from {manifest_path}...")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data if isinstance(data, list) else data.get("samples", [])
    print(f"Loaded {len(samples)} samples from manifest.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if not images_dir.is_absolute():
        images_dir = _PROJECT_ROOT / images_dir

    # Perform deterministic split
    import random
    rng = random.Random(random_seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_split)) if len(shuffled) > 1 else 0
    val_set = shuffled[:val_count]
    train_set = shuffled[val_count:]

    def prepare_split(split_samples, split_name):
        prepared = []
        for sample in split_samples:
            image_path = _resolve_sample_image(sample, images_dir)
            if image_path is None:
                raise FileNotFoundError(
                    f"{sample.get('id', '<unknown>')}: no image found. "
                    "Provide licensed image files under --images_dir or set an image path in the manifest."
                )
            prepared.append({**sample, "image": str(image_path), "split": split_name})
        return prepared

    train_set = prepare_split(train_set, "train")
    val_set = prepare_split(val_set, "validation")

    train_path = output_dir / "train_manifest.json"
    val_path = output_dir / "val_manifest.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_set, f, indent=2)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_set, f, indent=2)

    print(f"[SUCCESS] Prepared {len(train_set)} train samples -> {train_path}")
    print(f"[SUCCESS] Prepared {len(val_set)} validation samples -> {val_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare and split Indian Food Dataset")
    parser.add_argument("--manifest", type=str, default="data/indian_food/sample_manifest.json")
    parser.add_argument("--images_dir", type=str, default="data/indian_food/images")
    parser.add_argument("--output_dir", type=str, default="data/indian_food/splits")
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        manifest_path=Path(args.manifest),
        images_dir=Path(args.images_dir),
        output_dir=Path(args.output_dir),
        val_split=args.val_split,
        random_seed=args.seed
    )


if __name__ == "__main__":
    main()

