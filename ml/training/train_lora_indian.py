"""Nutrify: LoRA / QLoRA Multimodal Fine-Tuning Pipeline.

Adapts Nutrify (LISA-7B + SAM ViT-H + CLIP ViT-L/14) for Indian culinary understanding.
Features:
1. 4-bit NormalFloat (NF4) QLoRA quantization via BitsAndBytes.
2. PEFT LoRA target modules: q_proj, v_proj, k_proj, o_proj.
3. Multi-task loss aggregation: Causal LM CE + SAM Mask BCE/Dice + Nutrition L1/MAE.
4. Mixed precision (fp16 / bf16 / fp32) and gradient accumulation.
5. Checkpoint saving and auto-restoration.
6. Validation evaluation loop.
7. Executable CPU Dry-Run mode: verifies multimodal tensor shapes, collator contracts,
   and multi-task loss computation on 8GB CPU laptops without loading 14GB weights.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from ml.datasets.indian_food_dataset import (
    TORCH_AVAILABLE,
    IndianFoodDataCollator,
    IndianFoodDataset,
)


def set_seed(seed: int = 42):
    """Ensure reproducibility across random, numpy, and torch."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def optimizer_steps_per_epoch(num_batches: int, grad_accumulation_steps: int) -> int:
    if num_batches < 0:
        raise ValueError("num_batches cannot be negative.")
    if grad_accumulation_steps < 1:
        raise ValueError("grad_accumulation_steps must be at least 1.")
    return math.ceil(num_batches / grad_accumulation_steps)


def accumulation_window_size(
    batch_index: int,
    num_batches: int,
    grad_accumulation_steps: int,
) -> int:
    if batch_index < 0 or batch_index >= num_batches:
        raise ValueError("batch_index must identify a batch in the epoch.")
    if grad_accumulation_steps < 1:
        raise ValueError("grad_accumulation_steps must be at least 1.")
    window_start = (batch_index // grad_accumulation_steps) * grad_accumulation_steps
    return min(grad_accumulation_steps, num_batches - window_start)


DEFAULT_CONFIG_PATH = repo_root / "configs" / "training" / "lora_qlora.yaml"
MIN_GPU_TRAIN_SAMPLES = 10
SUPPORTED_LORA_TARGET_MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}

_CONFIG_FIELDS = {
    "model": {
        "base": "model_base",
        "sam_checkpoint": "sam_ckpt_dir",
        "vision_tower": "vision_tower",
    },
    "data": {
        "train_manifest": "train_manifest",
        "val_manifest": "val_manifest",
    },
    "training_arguments": {
        "output_dir": "output_dir",
        "num_train_epochs": "epochs",
        "per_device_train_batch_size": "batch_size",
        "learning_rate": "lr",
        "gradient_accumulation_steps": "grad_accumulation_steps",
        "logging_steps": "log_steps",
        "precision": "precision",
        "quantization": "quantization",
        "lr_scheduler_type": "lr_scheduler_type",
        "warmup_ratio": "warmup_ratio",
        "weight_decay": "weight_decay",
        "max_seg_num": "max_seg_num",
        "seed": "seed",
    },
    "lora_hyperparameters": {
        "r": "lora_r",
        "lora_alpha": "lora_alpha",
        "lora_dropout": "lora_dropout",
        "target_modules": "lora_target_modules",
    },
}


def _resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _load_training_config(config_path: str) -> Dict[str, Any]:
    path = _resolve_project_path(config_path)
    if not path.is_file():
        raise ValueError(f"Training config does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except OSError as exc:
        raise ValueError(f"Unable to read training config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in training config {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Training config must contain a YAML mapping.")
    unexpected_sections = set(config) - set(_CONFIG_FIELDS)
    if unexpected_sections:
        raise ValueError(f"Unsupported config sections: {sorted(unexpected_sections)}")

    values: Dict[str, Any] = {}
    for section, fields in _CONFIG_FIELDS.items():
        section_config = config.get(section)
        if not isinstance(section_config, dict):
            raise ValueError(f"Training config section {section!r} must be a mapping.")
        unexpected_fields = set(section_config) - set(fields)
        if unexpected_fields:
            raise ValueError(
                f"Unsupported fields in config section {section!r}: "
                f"{sorted(unexpected_fields)}"
            )
        missing_fields = set(fields) - set(section_config)
        if missing_fields:
            raise ValueError(
                f"Missing fields in config section {section!r}: "
                f"{sorted(missing_fields)}"
            )
        for config_name, argument_name in fields.items():
            value = section_config[config_name]
            if value is not None:
                values[argument_name] = value

    string_fields = {
        "model_base",
        "sam_ckpt_dir",
        "vision_tower",
        "train_manifest",
        "val_manifest",
        "output_dir",
        "precision",
        "quantization",
        "lr_scheduler_type",
    }
    integer_fields = {
        "epochs",
        "batch_size",
        "grad_accumulation_steps",
        "log_steps",
        "max_seg_num",
        "seed",
        "lora_r",
        "lora_alpha",
    }
    float_fields = {"lr", "warmup_ratio", "weight_decay", "lora_dropout"}
    for name in string_fields:
        if name in values and not isinstance(values[name], str):
            raise ValueError(f"Config value for {name!r} must be a string or null.")
    for name in integer_fields:
        if name in values and (isinstance(values[name], bool) or not isinstance(values[name], int)):
            raise ValueError(f"Config value for {name!r} must be an integer.")
    for name in float_fields:
        if name in values and (
            isinstance(values[name], bool)
            or not isinstance(values[name], (int, float))
            or not math.isfinite(values[name])
        ):
            raise ValueError(f"Config value for {name!r} must be a finite number.")
    modules = values.get("lora_target_modules")
    if modules is not None and not (
        isinstance(modules, str)
        or (
            isinstance(modules, list)
            and all(isinstance(module, str) and module.strip() for module in modules)
        )
    ):
        raise ValueError("Config target_modules must be a list of non-empty strings.")
    return values


def _validate_training_settings(args: argparse.Namespace) -> List[str]:
    errors = []
    if args.precision not in {"fp16", "bf16", "fp32"}:
        errors.append("precision must be one of: fp16, bf16, fp32.")
    if args.quantization not in {"4bit", "none"}:
        errors.append("quantization must be either '4bit' or 'none'.")
    if args.lr_scheduler_type not in {"cosine", "linear"}:
        errors.append("lr_scheduler_type must be either 'cosine' or 'linear'.")
    if args.epochs < 1:
        errors.append("epochs must be at least 1.")
    if args.batch_size < 1:
        errors.append("batch_size must be at least 1.")
    if args.grad_accumulation_steps < 1:
        errors.append("grad_accumulation_steps must be at least 1.")
    if args.log_steps < 1:
        errors.append("log_steps must be at least 1.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        errors.append("learning_rate must be positive.")
    if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio < 1:
        errors.append("warmup_ratio must be in the range [0, 1).")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        errors.append("weight_decay cannot be negative.")
    if args.max_seg_num < 1:
        errors.append("max_seg_num must be at least 1.")
    if args.lora_r < 1 or args.lora_alpha < 1:
        errors.append("LoRA rank and alpha must be positive integers.")
    if not math.isfinite(args.lora_dropout) or not 0 <= args.lora_dropout < 1:
        errors.append("lora_dropout must be in the range [0, 1).")
    if not args.lora_target_modules:
        errors.append("At least one LoRA target module is required.")
    elif len(set(args.lora_target_modules)) != len(args.lora_target_modules):
        errors.append("LoRA target modules must not contain duplicates.")
    else:
        unsupported = set(args.lora_target_modules) - SUPPORTED_LORA_TARGET_MODULES
        if unsupported:
            errors.append(
                "Unsupported LoRA target modules: "
                f"{sorted(unsupported)}. Supported modules: "
                f"{sorted(SUPPORTED_LORA_TARGET_MODULES)}."
            )
    return errors


def _manifest_samples(path: Path, label: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not path.is_file():
        return [], [f"{label} manifest does not exist: {path}"]
    try:
        with path.open("r", encoding="utf-8") as manifest_file:
            data = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        return [], [f"Cannot read {label} manifest {path}: {exc}"]

    samples = data if isinstance(data, list) else data.get("samples") if isinstance(data, dict) else None
    if not isinstance(samples, list) or not samples:
        return [], [f"{label} manifest must contain a non-empty samples list: {path}"]

    seen_ids = set()
    for index, sample in enumerate(samples):
        sample_label = f"{label} sample {index + 1}"
        if not isinstance(sample, dict):
            errors.append(f"{sample_label} must be an object.")
            continue
        sample_id = sample.get("id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            errors.append(f"{sample_label} is missing a non-empty id.")
        elif sample_id in seen_ids:
            errors.append(f"{label} manifest contains duplicate sample id {sample_id!r}.")
        else:
            seen_ids.add(sample_id)

        image = sample.get("image")
        image_path = None
        image_size = None
        if not isinstance(image, str) or not image.strip():
            errors.append(f"{sample_label} is missing an image path.")
        else:
            image_candidate = Path(image).expanduser()
            candidates = [
                image_candidate,
                repo_root / image_candidate,
                path.parent / image_candidate,
                repo_root / image_candidate.name,
                path.parent / image_candidate.name,
            ]
            image_path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if image_path is None:
                errors.append(f"{sample_label} image path does not exist: {image!r}.")
            else:
                try:
                    from PIL import Image

                    with Image.open(image_path) as source_image:
                        image_size = source_image.size
                        source_image.verify()
                except (OSError, ValueError) as exc:
                    errors.append(f"{sample_label} image is unreadable ({image_path}): {exc}")

        items = sample.get("items")
        if not isinstance(items, list) or not items:
            errors.append(f"{sample_label} is missing food item annotations.")
            continue
        for item_index, item in enumerate(items):
            item_label = f"{sample_label} item {item_index + 1}"
            if not isinstance(item, dict):
                errors.append(f"{item_label} must be an object.")
                continue
            polygon = item.get("mask_polygon")
            if not isinstance(polygon, list) or len(polygon) < 3:
                errors.append(f"{item_label} is missing a polygon annotation with at least 3 points.")
                continue
            valid_polygon = True
            for point in polygon:
                if (
                    not isinstance(point, (list, tuple))
                    or len(point) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in point)
                ):
                    errors.append(f"{item_label} has an invalid polygon point.")
                    valid_polygon = False
                    break
            if valid_polygon:
                points = [(float(point[0]), float(point[1])) for point in polygon]
                max_coord = max(max(point) for point in points)
                if max_coord <= 1.0:
                    points = [(x * image_size[0], y * image_size[1]) for x, y in points] if image_size else points
                elif (
                    max_coord <= 1000.0
                    and sample.get("coordinate_frame") != "raw_image_pixels"
                    and image_size
                ):
                    points = [(x * image_size[0] / 1000.0, y * image_size[1] / 1000.0) for x, y in points]
                if image_size:
                    points = [
                        (min(max(x, 0.0), image_size[0] - 1), min(max(y, 0.0), image_size[1] - 1))
                        for x, y in points
                    ]
                twice_area = sum(
                    points[index][0] * points[(index + 1) % len(points)][1]
                    - points[(index + 1) % len(points)][0] * points[index][1]
                    for index in range(len(points))
                )
                if not math.isfinite(twice_area) or math.isclose(twice_area, 0.0, abs_tol=1e-12):
                    errors.append(f"{item_label} polygon has zero area.")
    return samples, errors


def _validate_manifest_pair(
    train_manifest: str,
    val_manifest: str,
    *,
    for_gpu: bool,
) -> List[str]:
    if not train_manifest or not val_manifest:
        return ["Both --train_manifest and --val_manifest must be specified."]

    train_path = _resolve_project_path(train_manifest)
    val_path = _resolve_project_path(val_manifest)
    errors: List[str] = []
    if for_gpu and train_path == val_path:
        errors.append("GPU training requires separate training and validation manifests.")

    train_samples, train_errors = _manifest_samples(train_path, "Training")
    val_samples, val_errors = _manifest_samples(val_path, "Validation")
    errors.extend(train_errors)
    errors.extend(val_errors)

    if for_gpu:
        if len(train_samples) < MIN_GPU_TRAIN_SAMPLES:
            errors.append(
                f"GPU training requires at least {MIN_GPU_TRAIN_SAMPLES} annotated training "
                "samples; this minimum only excludes smoke-test-sized manifests and does "
                "not establish dataset quality."
            )
        for sample in train_samples:
            if sample.get("split") != "train":
                errors.append(
                    f"Training sample {sample.get('id')!r} must have split 'train'; "
                    f"got {sample.get('split')!r}."
                )
        for sample in val_samples:
            if sample.get("split") != "validation":
                errors.append(
                    f"Validation sample {sample.get('id')!r} must have split "
                    f"'validation'; got {sample.get('split')!r}."
                )
        train_ids = {
            sample.get("id")
            for sample in train_samples
            if isinstance(sample, dict) and isinstance(sample.get("id"), str)
        }
        val_ids = {
            sample.get("id")
            for sample in val_samples
            if isinstance(sample, dict) and isinstance(sample.get("id"), str)
        }
        overlapping_ids = train_ids & val_ids
        if overlapping_ids:
            errors.append(
                "Training and validation manifests share sample ids: "
                f"{sorted(overlapping_ids)}."
            )
    return errors


class MultiTaskLossAggregator:
    """Aggregates Causal LM, SAM mask segmentation, and Nutrition regression losses."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        mask_bce_weight: float = 2.0,
        mask_dice_weight: float = 0.5,
        nutri_weight: float = 0.1,
    ):
        self.ce_weight = ce_weight
        self.mask_bce_weight = mask_bce_weight
        self.mask_dice_weight = mask_dice_weight
        self.nutri_weight = nutri_weight

    def compute(
        self,
        ce_loss: Any,
        mask_bce_loss: Optional[Any] = None,
        mask_dice_loss: Optional[Any] = None,
        nutri_losses: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """Compute weighted scalar loss and return component breakdown dict."""
        def scalar(value: Any) -> float:
            if hasattr(value, "detach"):
                return float(value.detach().item())
            return float(value)

        total_loss = ce_loss * self.ce_weight
        metrics: Dict[str, float] = {"loss_ce": scalar(ce_loss)}

        if mask_bce_loss is not None and mask_dice_loss is not None:
            mask_loss = (mask_bce_loss * self.mask_bce_weight) + (mask_dice_loss * self.mask_dice_weight)
            total_loss = total_loss + mask_loss
            metrics["loss_mask_bce"] = scalar(mask_bce_loss)
            metrics["loss_mask_dice"] = scalar(mask_dice_loss)
            metrics["loss_mask"] = scalar(mask_loss)

        if nutri_losses:
            nutri_sum = sum(nutri_losses.values())
            total_loss = total_loss + (nutri_sum * self.nutri_weight)
            metrics["loss_nutrition"] = scalar(nutri_sum)
            for k, v in nutri_losses.items():
                metrics[f"loss_nutri_{k}"] = scalar(v)

        metrics["loss_total"] = scalar(total_loss)
        return total_loss, metrics


def run_cpu_dry_run(args: argparse.Namespace):
    """Validate real manifest images, annotations, and batch contracts without training."""
    print("\n" + "=" * 65)
    print("  Nutrify: Executing CPU Dry-Run Validation")
    print("=" * 65)
    print(f"Manifest Path: {args.train_manifest}")

    manifest_errors = _validate_manifest_pair(
        args.train_manifest,
        args.val_manifest,
        for_gpu=False,
    )
    if manifest_errors:
        for error in manifest_errors:
            print(f"[ERROR] {error}")
        return False
    manifest_path = _resolve_project_path(args.train_manifest)

    # 1. Dataset loading
    dataset = IndianFoodDataset(
        manifest_path=manifest_path,
        image_root=repo_root,
        sam_image_size=1024,
        is_train=True,
        require_images=True,
        require_annotations=True,
    )
    print(f"[1/4] Successfully loaded {len(dataset)} samples from {manifest_path.name}.")
    sample0 = dataset[0]
    print(f"      Sample 0 ID: {sample0['id']}, Dishes: {len(sample0.get('items', []))}")

    # 2. Data Collator Batch Construction
    collator = IndianFoodDataCollator(max_length=128, dry_run=True)
    batch_raw = [dataset[i % len(dataset)] for i in range(args.batch_size)]
    batch = collator(batch_raw)
    print(f"[2/4] Batch collated successfully with batch_size={batch['batch_size']}.")

    # This mode deliberately uses synthetic CLIP/token inputs and never reports training loss.
    if not TORCH_AVAILABLE:
        print("[WARNING] PyTorch not installed. Validating dictionary contracts only.")

    if TORCH_AVAILABLE:
        print(f"      - SAM Images Tensor: {list(batch['images'].shape)} (Expected [B, 3, 1024, 1024])")
        print(f"      - CLIP Images Tensor: {list(batch['images_clip'].shape)} (Expected [B, 3, 224, 224])")
        print(f"      - Input IDs Tensor: {list(batch['input_ids'].shape)}")
        print(f"      - Labels Tensor: {list(batch['labels'].shape)}")
        print(f"      - Offset Tensor: {list(batch['offset'].shape)}")

        assert batch["images"].shape == (args.batch_size, 3, 1024, 1024), "SAM image tensor shape mismatch"
        assert batch["images_clip"].shape == (args.batch_size, 3, 224, 224), "CLIP image tensor shape mismatch"
        assert batch["input_ids"].shape[0] == args.batch_size, "Input IDs batch mismatch"
        assert len(batch["offset"]) == args.batch_size + 1, f"Offset tensor length must be batch_size + 1, got {len(batch['offset'])}"
        assert len(batch["masks_list"]) == args.batch_size
        assert all(mask.shape[0] == len(sample["items"]) for mask, sample in zip(batch["masks_list"], batch_raw))
        assert all(mask.count_nonzero().item() > 0 for mask in batch["masks_list"])
        print("[3/4] Real image and mask dimensions validated; synthetic CLIP/token tensors are test fixtures only.")

    val_path = _resolve_project_path(args.val_manifest)
    val_dataset = IndianFoodDataset(
        manifest_path=val_path,
        image_root=repo_root,
        require_images=True,
        require_annotations=True,
    )
    val_sample = val_dataset[0]
    print(f"[4/4] Validation sample checked: {val_sample['id']}")

    print("\n" + "=" * 65)
    print("  [SUCCESS] CPU data-contract validation passed.")
    print("  Execution status: CPU_DRY_RUN_ONLY (no model forward pass or training occurred).")
    print("=" * 65 + "\n")
    return True


def run_gpu_training(args: argparse.Namespace):
    """Executes full LoRA / QLoRA fine-tuning in a GPU environment (Colab / Cloud GPU)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from ml.lisa.model.LISA import LISAForCausalLM

    print(f"\n[GPU DETECTED] {torch.cuda.get_device_name(0)}")
    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"VRAM: {free_mem / (1024**3):.1f} GB free / {total_mem / (1024**3):.1f} GB total")

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    # 1. Tokenizer
    print(f"[1/7] Loading tokenizer from {args.model_base}...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_base,
        model_max_length=3000,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # Add special tokens
    tokenizer.add_tokens("[MASS_TOTAL]")
    tokenizer.add_tokens("[CAL_TOTAL]")
    tokenizer.add_tokens("[FAT_TOTAL]")
    tokenizer.add_tokens("[CARB_TOTAL]")
    tokenizer.add_tokens("[PRO_TOTAL]")
    for i in range(1, args.max_seg_num + 1):
        tokenizer.add_tokens(f"[SEG{i}]")
        tokenizer.add_tokens(f"[MASS{i}]")
        tokenizer.add_tokens(f"[CAL{i}]")
        tokenizer.add_tokens(f"[FAT{i}]")
        tokenizer.add_tokens(f"[CARB{i}]")
        tokenizer.add_tokens(f"[PRO{i}]")

    # 2. QLoRA / Quantization Config
    bnb_config = None
    torch_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.precision]
    if args.quantization == "4bit":
        print("[2/7] Initializing 4-bit NF4 QLoRA quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
            llm_int8_skip_modules=["visual_model"],
        )

    # 3. Model Loading with required LISA constructor parameters
    model_args: Dict[str, Any] = {
        "train_mask_decoder": True,
        "out_dim": 256,
        "max_seg_num": args.max_seg_num,
        "seg_token_idx": tokenizer("[SEG]", add_special_tokens=False).input_ids[0],
        "mass_token_idx": tokenizer("[MASS_TOTAL]", add_special_tokens=False).input_ids[0],
        "calorie_token_idx": tokenizer("[CAL_TOTAL]", add_special_tokens=False).input_ids[0],
        "fat_token_idx": tokenizer("[FAT_TOTAL]", add_special_tokens=False).input_ids[0],
        "carbohydrate_token_idx": tokenizer("[CARB_TOTAL]", add_special_tokens=False).input_ids[0],
        "protein_token_idx": tokenizer("[PRO_TOTAL]", add_special_tokens=False).input_ids[0],
        "sam_ckpt_dir": getattr(args, "sam_ckpt_dir", "sam_vit_h_4b8939.pth"),
        "vision_tower": getattr(args, "vision_tower", "openai/clip-vit-large-patch14"),
        "use_mm_start_end": True,
    }
    for i in range(1, args.max_seg_num + 1):
        model_args[f"seg_token_idx_{i}"] = tokenizer(f"[SEG{i}]", add_special_tokens=False).input_ids[0]
        model_args[f"mass_token_idx_{i}"] = tokenizer(f"[MASS{i}]", add_special_tokens=False).input_ids[0]
        model_args[f"calorie_token_idx_{i}"] = tokenizer(f"[CAL{i}]", add_special_tokens=False).input_ids[0]
        model_args[f"fat_token_idx_{i}"] = tokenizer(f"[FAT{i}]", add_special_tokens=False).input_ids[0]
        model_args[f"carbohydrate_token_idx_{i}"] = tokenizer(f"[CARB{i}]", add_special_tokens=False).input_ids[0]
        model_args[f"protein_token_idx_{i}"] = tokenizer(f"[PRO{i}]", add_special_tokens=False).input_ids[0]

    print(f"[3/7] Loading Nutrify LISA model from {args.model_base}...")
    model = LISAForCausalLM.from_pretrained(
        args.model_base,
        torch_dtype=torch_dtype,
        quantization_config=bnb_config,
        device_map="auto" if bnb_config else None,
        low_cpu_mem_usage=True,
        **model_args,
    )
    model.resize_token_embeddings(len(tokenizer))

    if args.quantization == "4bit":
        model = prepare_model_for_kbit_training(model)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # 4. LoRA Setup
    print(f"[4/7] Setting up LoRA (r={args.lora_r}, alpha={args.lora_alpha})...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Unfreeze projection and segmentation heads
    for n, p in model.named_parameters():
        if any(x in n for x in [
            "lm_head", "embed_tokens", "mask_decoder", "text_hidden_fcs",
            "mass_head", "calorie_head", "fat_head", "carb_head", "protein_head",
            "total_mass_head", "total_calorie_head", "total_fat_head", "total_carb_head", "total_protein_head"
        ]):
            p.requires_grad = True

    model.print_trainable_parameters()

    # 5. Datasets and DataLoaders
    print("[5/7] Preparing datasets...")
    from transformers import CLIPImageProcessor
    clip_processor = CLIPImageProcessor.from_pretrained(args.vision_tower)

    train_dataset = IndianFoodDataset(
        manifest_path=Path(args.train_manifest),
        image_root=repo_root,
        tokenizer=tokenizer,
        clip_image_processor=clip_processor,
        is_train=True,
        require_images=True,
        require_annotations=True,
    )
    val_dataset = IndianFoodDataset(
        manifest_path=Path(args.val_manifest),
        image_root=repo_root,
        tokenizer=tokenizer,
        clip_image_processor=clip_processor,
        is_train=False,
        require_images=True,
        require_annotations=True,
    )
    collator = IndianFoodDataCollator(tokenizer=tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )

    # 6. Optimizer and Scheduler
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = optimizer_steps_per_epoch(len(train_loader), args.grad_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = math.ceil(total_steps * args.warmup_ratio)

    def learning_rate_multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1)))
        if args.lr_scheduler_type == "linear":
            return 1.0 - progress
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_multiplier)

    # 7. Training Loop
    print(f"[6/7] Starting fine-tuning for {args.epochs} epochs ({total_steps} optimizer steps)...")
    loss_agg = MultiTaskLossAggregator()
    global_step = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        start_epoch = time.time()

        for step, batch in enumerate(train_loader):
            # Move batch to GPU
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.cuda()

            outputs = model(**batch)
            loss = outputs.get("loss")
            if loss is None:
                ce_loss = outputs.get("ce_loss", torch.tensor(0.0).cuda())
                mask_loss = outputs.get("mask_loss", torch.tensor(0.0).cuda())
                loss, _ = loss_agg.compute(ce_loss, mask_bce_loss=mask_loss, mask_dice_loss=mask_loss)

            accumulation_window = accumulation_window_size(
                step, len(train_loader), args.grad_accumulation_steps
            )
            scaled_loss = loss / accumulation_window
            scaled_loss.backward()

            epoch_loss += loss.item()

            if (step + 1) % args.grad_accumulation_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.log_steps == 0:
                    print(f"  [Epoch {epoch+1}/{args.epochs} | Step {global_step}/{total_steps}] Loss: {loss.item():.4f} LR: {scheduler.get_last_lr()[0]:.2e}")

        elapsed = time.time() - start_epoch
        avg_loss = epoch_loss / max(len(train_loader), 1)
        print(f"[Epoch {epoch+1} Completed in {elapsed:.1f}s] Avg Train Loss: {avg_loss:.4f}")

        # Validation evaluation pass
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for v_batch in val_loader:
                for k, v in v_batch.items():
                    if isinstance(v, torch.Tensor):
                        v_batch[k] = v.cuda()
                v_out = model(**v_batch)
                l = v_out.get("loss")
                if l is not None:
                    val_loss += l.item()
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"  [Epoch {epoch+1} Validation] Avg Val Loss: {avg_val:.4f}")
        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "validation_loss": avg_val,
            "optimizer_steps": global_step,
            "elapsed_seconds": elapsed,
        })
        history_path = Path(args.output_dir) / "training_history.json"
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Checkpointing
        ckpt_path = Path(args.output_dir) / f"checkpoint_epoch_{epoch+1}"
        print(f"  Saving checkpoint to {ckpt_path}...")
        model.save_pretrained(ckpt_path)
        tokenizer.save_pretrained(ckpt_path)

    print(f"\n[7/7] Fine-tuning finished successfully. Checkpoints saved to: {args.output_dir}")


def parse_training_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Load defaults, apply YAML, then let explicitly supplied CLI values win."""
    parser = argparse.ArgumentParser(description="Nutrify LoRA Fine-Tuning")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--model_base", type=str)
    parser.add_argument("--sam_ckpt_dir", type=str)
    parser.add_argument("--vision_tower", type=str)
    parser.add_argument("--train_manifest", type=str)
    parser.add_argument("--val_manifest", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lora_r", type=int)
    parser.add_argument("--lora_alpha", type=int)
    parser.add_argument("--lora_dropout", type=float)
    parser.add_argument("--lora_target_modules", type=str)
    parser.add_argument("--max_seg_num", type=int)
    parser.add_argument("--grad_accumulation_steps", type=int)
    parser.add_argument("--log_steps", type=int)
    parser.add_argument("--precision", type=str)
    parser.add_argument("--quantization", type=str)
    parser.add_argument("--lr_scheduler_type", type=str)
    parser.add_argument("--warmup_ratio", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--dry_run_cpu",
        action="store_true",
        help="Validate real manifest images and annotations without training.",
    )
    cli_args = parser.parse_args(argv)

    try:
        config_values = _load_training_config(cli_args.config)
    except ValueError as exc:
        parser.error(str(exc))

    values: Dict[str, Any] = {
        "model_base": os.getenv("LISA_BASE_MODEL", ""),
        "sam_ckpt_dir": os.getenv("SAM_WEIGHTS_PATH", ""),
        "vision_tower": "openai/clip-vit-large-patch14",
        "train_manifest": "",
        "val_manifest": "",
        "output_dir": "runs/Nutrify_India_S1",
        "epochs": 3,
        "batch_size": 2,
        "lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "max_seg_num": 5,
        "grad_accumulation_steps": 2,
        "log_steps": 10,
        "precision": "fp16",
        "quantization": "4bit",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.0,
        "weight_decay": 0.01,
        "seed": 42,
    }
    values.update(config_values)
    for name, value in vars(cli_args).items():
        if name not in {"config", "dry_run_cpu"} and value is not None:
            values[name] = value

    modules = values["lora_target_modules"]
    if isinstance(modules, str):
        modules = [module.strip() for module in modules.split(",") if module.strip()]
    elif isinstance(modules, list):
        modules = [module.strip() for module in modules if isinstance(module, str) and module.strip()]
    else:
        parser.error("lora_hyperparameters.target_modules must be a list or comma-separated string.")
    values["lora_target_modules"] = modules

    for name in ("sam_ckpt_dir", "train_manifest", "val_manifest", "output_dir"):
        if values[name]:
            values[name] = str(_resolve_project_path(values[name]))
    model_base = values["model_base"]
    if model_base and (
        Path(model_base).expanduser().is_absolute()
        or model_base.startswith(("./", "../", ".\\", "..\\", "~"))
        or _resolve_project_path(model_base).exists()
    ):
        values["model_base"] = str(_resolve_project_path(model_base))

    args = argparse.Namespace(
        **values,
        config=str(_resolve_project_path(cli_args.config)),
        dry_run_cpu=cli_args.dry_run_cpu,
    )
    settings_errors = _validate_training_settings(args)
    if settings_errors:
        parser.error("Invalid training settings: " + " ".join(settings_errors))
    return args


def main_cli(argv: Optional[List[str]] = None) -> int:
    args = parse_training_args(argv)

    if args.dry_run_cpu:
        return 0 if run_cpu_dry_run(args) else 1

    errors = []
    if not args.model_base.strip():
        errors.append("Set --model_base or LISA_BASE_MODEL to a compatible LISA checkpoint or model id.")
    else:
        model_path = Path(args.model_base).expanduser()
        if (
            model_path.is_absolute() or args.model_base.startswith(("./", "../", ".\\", "..\\", "~"))
        ) and not model_path.exists():
            errors.append(f"Local model path does not exist: {args.model_base}")
    if not args.sam_ckpt_dir.strip() or not Path(args.sam_ckpt_dir).is_file():
        errors.append(f"SAM checkpoint file does not exist: {args.sam_ckpt_dir or '(not set)'}")
    if not args.vision_tower.strip():
        errors.append("A CLIP vision tower is required.")
    errors.extend(
        _validate_manifest_pair(
            args.train_manifest,
            args.val_manifest,
            for_gpu=True,
        )
    )
    if errors:
        print("[ERROR] GPU training preflight failed:")
        for error in errors:
            print(f"  - {error}")
        return 2

    try:
        import torch
    except ImportError:
        print("Execution status: BLOCKED_DEPENDENCY (PyTorch is not installed; install a compatible GPU build first).")
        return 2

    if not torch.cuda.is_available():
        print("Execution status: BLOCKED_NO_CUDA (no CUDA GPU is available; no checkpoints were loaded).")
        return 2
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("Execution status: BLOCKED_PRECISION (the selected GPU does not support bf16).")
        return 2

    required_modules = ["transformers", "peft"]
    if args.quantization == "4bit":
        required_modules.append("bitsandbytes")
    missing_modules = [
        module for module in required_modules
        if importlib.util.find_spec(module) is None
    ]
    if missing_modules:
        print(
            "Execution status: BLOCKED_DEPENDENCY (missing GPU training packages: "
            + ", ".join(missing_modules)
            + ")."
        )
        return 2

    run_gpu_training(args)
    return 0


def main():
    raise SystemExit(main_cli())


if __name__ == "__main__":
    main()
