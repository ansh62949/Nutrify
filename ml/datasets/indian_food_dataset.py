"""Indian Food Dataset Loader and Collator for FoodLMM Fine-Tuning.

Adapts Indian food annotations into the FoodLMM / LISA Stage 1 & Stage 2 format:
- CLIP image encoding tensor (3 x 224 x 224 or 336 x 336).
- SAM 1024-pixel longest-side padded image tensor.
- Conversational token sequences with <image> embeddings, [SEG] tokens,
  and [MASS], [CAL], [FAT], [CARB], [PRO] special tokens.
- Segmentation ground-truth masks.
- Regression targets for portion mass and nutrients.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object  # type: ignore


class IndianFoodDataset(Dataset):
    """PyTorch Dataset for Indian Food Multimodal Fine-Tuning."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        image_root: Union[str, Path],
        tokenizer: Optional[Any] = None,
        clip_image_processor: Optional[Any] = None,
        sam_image_size: int = 1024,
        max_tokens: int = 512,
        is_train: bool = True,
        require_images: bool = False,
        require_annotations: bool = False,
    ):
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root)
        self.tokenizer = tokenizer
        self.clip_image_processor = clip_image_processor
        self.sam_image_size = sam_image_size
        self.max_tokens = max_tokens
        self.is_train = is_train
        self.require_images = require_images
        self.require_annotations = require_annotations

        self.samples: List[Dict[str, Any]] = []
        self._load_manifest()

    def _load_manifest(self):
        """Loads and parses the dataset manifest."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            self.samples = data
        elif isinstance(data, dict) and "samples" in data:
            self.samples = data["samples"]
        else:
            raise ValueError("Manifest JSON must be a list of samples or contain a 'samples' key.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image_filename = sample.get("image")
        image_path: Optional[Path] = None
        if image_filename:
            candidate_p = Path(image_filename)
            candidates = [
                candidate_p,
                self.image_root / candidate_p,
                Path.cwd() / candidate_p,
                self.image_root / candidate_p.name,
                self.manifest_path.parent / candidate_p,
                self.manifest_path.parent / candidate_p.name,
            ]
            image_path = next((p.resolve() for p in candidates if p.exists()), None)

        if self.require_images and (not image_path or not image_path.exists()):
            raise FileNotFoundError(f"Image not found on disk: {image_path} (from {image_filename})")

        conversations = sample.get("conversations", [])
        items = sample.get("items", [])
        nutrition_targets = sample.get("nutrition_totals") or sample.get("nutrition") or {}

        result: Dict[str, Any] = {
            "id": sample.get("id", str(idx)),
            "image_path": str(image_path) if image_path else "",
            "conversations": conversations,
            "items": items,
            "masks": [],
            "nutrition": nutrition_targets,
        }

        if image_path and image_path.exists():
            from PIL import Image, ImageDraw
            import numpy as np

            with Image.open(image_path) as source_image:
                raw_image = source_image.convert("RGB")
            img_np = np.asarray(raw_image)
            h, w = img_np.shape[:2]

            if TORCH_AVAILABLE:
                if self.clip_image_processor:
                    clip_inputs = self.clip_image_processor(raw_image, return_tensors="pt")
                    result["clip_image"] = clip_inputs["pixel_values"].squeeze(0)

                scale = self.sam_image_size / max(h, w)
                new_h = max(1, int(round(h * scale)))
                new_w = max(1, int(round(w * scale)))
                resized = raw_image.resize((new_w, new_h), Image.Resampling.BILINEAR)
                tensor_img = torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1).contiguous().float()

                pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
                pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
                norm_img = (tensor_img - pixel_mean) / pixel_std
                padded_img = F.pad(
                    norm_img,
                    (0, self.sam_image_size - new_w, 0, self.sam_image_size - new_h),
                )
                result["sam_image"] = padded_img
                result["resize"] = (new_h, new_w)

            result["orig_size"] = (h, w)

            label_map = np.zeros((h, w), dtype=np.int64)
            for item_idx, item in enumerate(items, start=1):
                polygon = item.get("mask_polygon")
                if not polygon:
                    if self.require_annotations:
                        raise ValueError(
                            f"Sample {result['id']} item {item_idx} has no mask_polygon annotation."
                        )
                    continue

                points = np.asarray(polygon, dtype=np.float64)
                if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                    raise ValueError(
                        f"Sample {result['id']} item {item_idx} has malformed mask_polygon."
                    )

                max_coord = float(np.max(points))
                if max_coord <= 1.0:
                    points[:, 0] *= w
                    points[:, 1] *= h
                elif max_coord <= 1000.0 and sample.get("coordinate_frame") != "raw_image_pixels":
                    points[:, 0] *= w / 1000.0
                    points[:, 1] *= h / 1000.0

                points[:, 0] = np.clip(points[:, 0], 0, max(w - 1, 0))
                points[:, 1] = np.clip(points[:, 1], 0, max(h - 1, 0))
                polygon_mask = Image.new("L", (w, h), 0)
                ImageDraw.Draw(polygon_mask).polygon(
                    [tuple(point) for point in points.tolist()],
                    outline=1,
                    fill=1,
                )
                mask_array = np.array(polygon_mask, dtype=np.uint8, copy=True)
                result["masks"].append(mask_array)
                label_map[mask_array.astype(bool)] = item_idx

            result["label_map"] = label_map

        return result


class IndianFoodDataCollator:
    """Collates batch elements for FoodLMM / LISA distributed training.

    Constructs complete multimodal training tensors matching FoodLMM LISA signature:
    - images: SAM 1024x1024 padded image tensor (B x 3 x 1024 x 1024).
    - images_clip: CLIP 224x224 image tensor (B x 3 x 224 x 224).
    - input_ids: Padded conversation tokens (B x L).
    - labels: Conversation target tokens with prompt masked to -100 (B x L).
    - attention_masks: Attention mask tensor (B x L).
    - offset: Sample index offsets.
    - masks_list: Ground-truth binary segmentation masks.
    - Nutrient targets: mass_gt_list, calorie_gt_list, fat_gt_list, carb_gt_list, protein_gt_list.
    """

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        max_length: int = 512,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        dry_run: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.dry_run = dry_run

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        ids = [b["id"] for b in batch]
        conversations = [b["conversations"] for b in batch]
        items = [b["items"] for b in batch]
        nutrition = [b["nutrition"] for b in batch]

        # Extract per-item and total ground-truth nutrients
        mass_gt_list: List[List[float]] = []
        calorie_gt_list: List[List[float]] = []
        fat_gt_list: List[List[float]] = []
        carb_gt_list: List[List[float]] = []
        protein_gt_list: List[List[float]] = []

        total_mass_gt_list: List[List[float]] = []
        total_calorie_gt_list: List[List[float]] = []
        total_fat_gt_list: List[List[float]] = []
        total_carb_gt_list: List[List[float]] = []
        total_protein_gt_list: List[List[float]] = []

        for sample_items, sample_nutri in zip(items, nutrition):
            m_list, c_list, f_list, carb_l, p_list = [], [], [], [], []
            for itm in sample_items:
                # Canonical grams extraction without arbitrary defaults
                raw_g = itm.get("grams") if itm.get("grams") is not None else itm.get("estimated_grams")
                m_list.append(float(raw_g) if raw_g is not None else -1.0)

                # Canonical item-level nutrition extraction
                itm_nutri = itm.get("nutrition") or itm.get("ifct_nutrition") or {}
                c_val = itm_nutri.get("calories_kcal")
                c_list.append(float(c_val) if c_val is not None else -1.0)
                f_val = itm_nutri.get("fat_g")
                f_list.append(float(f_val) if f_val is not None else -1.0)
                carb_val = itm_nutri.get("carbohydrates_g")
                carb_l.append(float(carb_val) if carb_val is not None else -1.0)
                p_val = itm_nutri.get("protein_g")
                p_list.append(float(p_val) if p_val is not None else -1.0)

            mass_gt_list.append(m_list)
            calorie_gt_list.append(c_list)
            fat_gt_list.append(f_list)
            carb_gt_list.append(carb_l)
            protein_gt_list.append(p_list)

            tot = sample_nutri.get("nutrition_totals") or sample_nutri.get("total") or sample_nutri
            valid_m = [m for m in m_list if m > 0]
            total_mass_gt_list.append([sum(valid_m)] if valid_m else [-1.0])
            c_tot = tot.get("calories_kcal")
            total_calorie_gt_list.append([float(c_tot)] if c_tot is not None else [-1.0])
            f_tot = tot.get("fat_g")
            total_fat_gt_list.append([float(f_tot)] if f_tot is not None else [-1.0])
            carb_tot = tot.get("carbohydrates_g")
            total_carb_gt_list.append([float(carb_tot)] if carb_tot is not None else [-1.0])
            p_tot = tot.get("protein_g")
            total_protein_gt_list.append([float(p_tot)] if p_tot is not None else [-1.0])

        collated: Dict[str, Any] = {
            "ids": ids,
            "batch_size": len(batch),
            "conversations": conversations,
            "items": items,
            "mass_gt_list": mass_gt_list,
            "calorie_gt_list": calorie_gt_list,
            "fat_gt_list": fat_gt_list,
            "carb_gt_list": carb_gt_list,
            "protein_gt_list": protein_gt_list,
            "total_mass_gt_list": total_mass_gt_list,
            "total_calorie_gt_list": total_calorie_gt_list,
            "total_fat_gt_list": total_fat_gt_list,
            "total_carb_gt_list": total_carb_gt_list,
            "total_protein_gt_list": total_protein_gt_list,
            "resize_list": [b.get("resize", (1024, 1024)) for b in batch],
        }

        # Build PyTorch tensors if torch is available
        if TORCH_AVAILABLE:
            import torch
            has_clip = all("clip_image" in b for b in batch)
            has_sam = all("sam_image" in b for b in batch)

            if has_clip:
                collated["images_clip"] = torch.stack([b["clip_image"] for b in batch])
            elif self.dry_run:
                # Explicit synthetic dummy CLIP tensor for dry-run validation (B x 3 x 224 x 224)
                collated["images_clip"] = torch.zeros((len(batch), 3, 224, 224), dtype=torch.float32)
            else:
                raise ValueError("Batch elements are missing 'clip_image'. Normal training requires preprocessed real image tensors; synthetic zero tensors are restricted to dry_run=True.")

            if has_sam:
                collated["images"] = torch.stack([b["sam_image"] for b in batch])
            elif self.dry_run:
                # Explicit synthetic dummy SAM tensor for dry-run validation (B x 3 x 1024 x 1024)
                collated["images"] = torch.zeros((len(batch), 3, 1024, 1024), dtype=torch.float32)
            else:
                raise ValueError("Batch elements are missing 'sam_image'. Normal training requires preprocessed real image tensors; synthetic zero tensors are restricted to dry_run=True.")

            # Tokenize conversations if tokenizer is provided
            if self.tokenizer is not None:
                tokenized_list = []
                labels_list = []
                for conv in conversations:
                    # Assistant-only loss masking: prompt tokens set to ignore_index (-100)
                    sample_input_ids = []
                    sample_labels = []
                    for turn in conv:
                        role = turn.get("from", "").lower()
                        turn_text = turn.get("value", "")
                        turn_tokens = self.tokenizer.encode(turn_text, add_special_tokens=False)
                        sample_input_ids.extend(turn_tokens)
                        if role in ("human", "user"):
                            sample_labels.extend([self.ignore_index] * len(turn_tokens))
                        else:
                            sample_labels.extend(turn_tokens)

                    # Truncate to max_length
                    sample_input_ids = sample_input_ids[:self.max_length]
                    sample_labels = sample_labels[:self.max_length]
                    tokenized_list.append(torch.tensor(sample_input_ids, dtype=torch.long))
                    labels_list.append(torch.tensor(sample_labels, dtype=torch.long))

                # Pad sequences
                max_len = max(len(t) for t in tokenized_list) if tokenized_list else 1
                padded_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
                attention_masks = torch.zeros((len(batch), max_len), dtype=torch.long)
                labels = torch.full((len(batch), max_len), self.ignore_index, dtype=torch.long)

                for i, (tokens, lbls) in enumerate(zip(tokenized_list, labels_list)):
                    length = len(tokens)
                    padded_ids[i, :length] = tokens
                    attention_masks[i, :length] = 1
                    labels[i, :length] = lbls

                collated["input_ids"] = padded_ids
                collated["attention_masks"] = attention_masks
                collated["attention_mask"] = attention_masks
                collated["labels"] = labels
            else:
                if not self.dry_run:
                    raise ValueError("A tokenizer is required outside dry_run=True.")
                # Synthetic token tensors for dry-run validation
                seq_len = 32
                collated["input_ids"] = torch.ones((len(batch), seq_len), dtype=torch.long)
                collated["attention_masks"] = torch.ones((len(batch), seq_len), dtype=torch.long)
                collated["attention_mask"] = torch.ones((len(batch), seq_len), dtype=torch.long)
                collated["labels"] = torch.ones((len(batch), seq_len), dtype=torch.long)

            # Cumulative offset tensor with final boundary: len(offset) == batch_size + 1
            collated["offset"] = torch.arange(len(batch) + 1, dtype=torch.long)
            masks_list = []
            label_list = []
            for element in batch:
                masks = element.get("masks", [])
                if masks:
                    masks_list.append(torch.stack([torch.from_numpy(mask) for mask in masks]).float())
                elif self.dry_run:
                    height, width = element.get("orig_size", (1024, 1024))
                    masks_list.append(torch.zeros((len(element["items"]), height, width), dtype=torch.float32))
                else:
                    raise ValueError(
                        f"Sample {element['id']} has no real segmentation masks; training requires mask_polygon annotations."
                    )

                label_map = element.get("label_map")
                if label_map is not None:
                    label_list.append(torch.from_numpy(label_map).long())
                elif self.dry_run:
                    height, width = element.get("orig_size", (1024, 1024))
                    label_list.append(torch.zeros((height, width), dtype=torch.long))
                else:
                    raise ValueError(
                        f"Sample {element['id']} has no image-sized label map for LISA."
                    )

            collated["masks_list"] = masks_list
            collated["label_list"] = label_list
        elif any("image_path" in element or "label_map" in element for element in batch):
            import numpy as np

            masks_list = []
            label_list = []
            for element in batch:
                masks = element.get("masks", [])
                if masks:
                    masks_list.append(np.stack(masks).astype(np.float32))
                elif self.dry_run:
                    height, width = element.get("orig_size", (1024, 1024))
                    masks_list.append(np.zeros((len(element["items"]), height, width), dtype=np.float32))
                else:
                    raise ValueError(
                        f"Sample {element['id']} has no real segmentation masks; training requires mask_polygon annotations."
                    )

                label_map = element.get("label_map")
                if label_map is not None:
                    label_list.append(np.asarray(label_map, dtype=np.int64))
                elif self.dry_run:
                    height, width = element.get("orig_size", (1024, 1024))
                    label_list.append(np.zeros((height, width), dtype=np.int64))
                else:
                    raise ValueError(
                        f"Sample {element['id']} has no image-sized label map for LISA."
                    )

            collated["masks_list"] = masks_list
            collated["label_list"] = label_list

        return collated
