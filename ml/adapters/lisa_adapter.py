"""LISA-7B Multimodal Research Architecture Adapter for Nutrify.

Preserves the original Nutrify / LISA research architecture:
1. LLaVA-based LLaMA-7B multimodal language model.
2. CLIP ViT-L/14 image tower (openai/clip-vit-large-patch14).
3. SAM ViT-H prompt encoder and mask decoder.
4. text_hidden_fcs linear projection layer (LLM hidden dim -> 256 for SAM).
5. Multi-task regression heads for nutrient estimation ([MASS], [CAL], [FAT], [CARB], [PRO]).

In GPU environments (Colab / Cloud): loads checkpoints and executes real model.evaluate(...).
In CPU-only environments: validates configuration and raises informative ModelNotConfiguredError.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional

from nutrify.schemas import BoundingBox, BoundingMask, RecognitionCandidate
from nutrify.taxonomy import resolve_food
from .base import AdapterCapability, ModelNotConfiguredError, VisionLanguageAdapter
from .sam2_adapter import encode_rle_mask, extract_polygon_from_mask

logger = logging.getLogger(__name__)


def parse_lisa_generated_food_text(text: str, num_masks: int) -> List[Dict[str, Any]]:
    """Extracts actual food identities and culinary attributes from LISA assistant output text.

    Associates each segment [SEG1]..[SEGn] or sequential [SEG] with its preceding/surrounding
    dish mention. Resolves dishes against the Indian Food Taxonomy.
    If identity cannot be resolved, returns 'unknown_food' with low confidence and explicit reason.
    """
    identities: List[Dict[str, Any]] = []
    extracted_by_idx: Dict[int, str] = {}

    p1 = re.compile(r'([A-Za-z0-9\s\-/&]+?)\s*(?:is masked as|masked as|as|:)?\s*\[SEG(\d+)\]', re.IGNORECASE)
    for match in p1.finditer(text):
        phrase, idx_str = match.group(1).strip(), match.group(2)
        try:
            idx = int(idx_str)
            clean = re.sub(
                r'^(?:this meal contains|the meal contains|it contains|contains|and|the|a|an)\s+',
                '',
                phrase,
                flags=re.I,
            ).strip()
            if clean:
                extracted_by_idx[idx] = clean
        except ValueError:
            pass

    p2 = re.compile(r'\[SEG(\d+)\]\s*[:\-]?\s*([A-Za-z0-9\s\-/&]+?)(?=[,.\n\(\[]|\[SEG|$)', re.IGNORECASE)
    for match in p2.finditer(text):
        idx_str, phrase = match.group(1), match.group(2).strip()
        try:
            idx = int(idx_str)
            if idx not in extracted_by_idx and phrase:
                extracted_by_idx[idx] = phrase
        except ValueError:
            pass

    if not extracted_by_idx:
        seg_splits = re.split(r'\[SEG(?:\d+)?\]', text, flags=re.IGNORECASE)
        for i, chunk in enumerate(seg_splits[:-1]):
            clean = chunk.strip().split("\n")[-1].split(",")[-1].split("and ")[-1].strip()
            clean = re.sub(
                r'^(?:this meal contains|the meal contains|contains|and|the|a|an)\s+',
                '',
                clean,
                flags=re.I,
            ).strip()
            if clean:
                extracted_by_idx[i + 1] = clean

    for i in range(1, num_masks + 1):
        raw_phrase = extracted_by_idx.get(i)
        if raw_phrase:
            raw_clean = re.sub(r'^(?:approx\.?|about|\d+\s*g|\d+\s*kcal|\-)\s*', '', raw_phrase, flags=re.I).strip()
            resolved = resolve_food(raw_clean)
            if resolved:
                low = raw_clean.lower()
                if low == resolved.canonical_id or low == resolved.english_name.lower():
                    conf = 0.94
                elif any(a.lower() == low for a in resolved.aliases):
                    conf = 0.88
                else:
                    conf = 0.76

                identities.append({
                    "canonical_id": resolved.canonical_id,
                    "name": resolved.english_name,
                    "hindi_name": resolved.hindi_name,
                    "confidence": conf,
                    "category": resolved.category,
                    "cooking_method": resolved.cooking_method,
                    "likely_ingredients": list(resolved.primary_ingredients),
                    "is_known": True,
                })
                continue
            elif len(raw_clean) >= 3:
                identities.append({
                    "canonical_id": "unknown_food",
                    "name": raw_clean.title(),
                    "hindi_name": None,
                    "confidence": 0.45,
                    "category": "unclassified_dish",
                    "cooking_method": None,
                    "likely_ingredients": [],
                    "is_known": False,
                    "note": f"Dish phrase '{raw_clean}' extracted from generated text but absent from taxonomy.",
                })
                continue

        identities.append({
            "canonical_id": "unknown_food",
            "name": f"Unidentified Dish Region {i}",
            "hindi_name": None,
            "confidence": 0.20,
            "category": "unknown",
            "cooking_method": None,
            "likely_ingredients": [],
            "is_known": False,
            "note": "No corresponding dish identity generated in model text output.",
        })

    return identities


class NutrifyLisaAdapter(VisionLanguageAdapter):
    """Direct PyTorch adapter wrapping original Nutrify LISAForCausalLM + SAM ViT-H + CLIP ViT-L/14."""

    capabilities = AdapterCapability(
        can_analyze=True,
        can_segment=True,
        requires_gpu=True,
        requires_checkpoint=True,
        supported_precisions=["fp16", "bf16", "fp32"],
    )

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        sam_weights: Optional[str] = None,
        device: str = "cuda",
        precision: str = "fp16",
        vision_tower: str = "openai/clip-vit-large-patch14",
        image_size: int = 1024,
        max_seg_num: int = 5,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ):
        self.checkpoint_dir = checkpoint_dir or os.getenv("FOODLMM_CHECKPOINT_DIR")
        self.sam_weights = sam_weights or os.getenv("SAM_WEIGHTS_PATH", "sam_vit_h_4b8939.pth")
        self.device = device
        self.precision = precision
        self.vision_tower = vision_tower
        self.image_size = image_size
        self.max_seg_num = max_seg_num
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        self._model = None
        self._tokenizer = None
        self._clip_processor = None
        self._transform = None
        self.status = "PREPARED_NOT_EXECUTED"

    def validate_cpu_structure(self) -> Dict[str, Any]:
        """Validates configuration parameters and expected architecture layout on CPU."""
        return {
            "adapter_type": "NutrifyLisaAdapter",
            "device_configured": self.device,
            "precision": self.precision,
            "vision_tower": self.vision_tower,
            "image_size": self.image_size,
            "max_seg_num": self.max_seg_num,
            "checkpoint_dir": self.checkpoint_dir,
            "sam_weights": self.sam_weights,
            "is_checkpoint_configured": bool(self.checkpoint_dir and os.path.exists(self.checkpoint_dir)),
            "is_sam_weights_configured": bool(self.sam_weights and os.path.exists(self.sam_weights)),
        }

    def initialize(self, force: bool = False) -> bool:
        """Attempt to load PyTorch LISA checkpoint and dependencies."""
        if self._model is not None and not force:
            return True

        try:
            import torch
        except ImportError as exc:
            self.status = "NOT_CONFIGURED"
            raise ModelNotConfiguredError(
                "PyTorch is not installed in the local environment. "
                "Install PyTorch with CUDA or execute in Google Colab (notebooks/01_foodlmm_inference.ipynb)."
            ) from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                "Nutrify LISA-7B requires an NVIDIA GPU with at least 14GB VRAM. "
                "No CUDA GPU detected on host machine. "
                "Status: PREPARED_NOT_EXECUTED. Configure MODEL_MODE=mock or execute on Google Colab."
            )

        if not self.checkpoint_dir or not os.path.exists(self.checkpoint_dir):
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                f"LISA checkpoint directory not found: '{self.checkpoint_dir}'. "
                "Mount pretrained weights or download Nutrify checkpoint to execute inference. "
                "Status: PREPARED_NOT_EXECUTED."
            )

        try:
            from transformers import AutoTokenizer, CLIPImageProcessor
            from ml.lisa.model.LISA import LISAForCausalLM
            from ml.lisa.model.segment_anything.utils.transforms import ResizeLongestSide

            logger.info("Loading Nutrify tokenizer from %s...", self.checkpoint_dir)
            tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint_dir,
                model_max_length=3000,
                padding_side="right",
                use_fast=False,
            )
            tokenizer.pad_token = tokenizer.unk_token

            tokenizer.add_tokens("[MASS_TOTAL]")
            tokenizer.add_tokens("[CAL_TOTAL]")
            tokenizer.add_tokens("[FAT_TOTAL]")
            tokenizer.add_tokens("[CARB_TOTAL]")
            tokenizer.add_tokens("[PRO_TOTAL]")

            model_args: Dict[str, Any] = {
                "train_mask_decoder": False,
                "out_dim": 256,
                "max_seg_num": self.max_seg_num,
                "seg_token_idx": tokenizer("[SEG]", add_special_tokens=False).input_ids[0],
                "mass_token_idx": tokenizer("[MASS_TOTAL]", add_special_tokens=False).input_ids[0],
                "calorie_token_idx": tokenizer("[CAL_TOTAL]", add_special_tokens=False).input_ids[0],
                "fat_token_idx": tokenizer("[FAT_TOTAL]", add_special_tokens=False).input_ids[0],
                "carbohydrate_token_idx": tokenizer("[CARB_TOTAL]", add_special_tokens=False).input_ids[0],
                "protein_token_idx": tokenizer("[PRO_TOTAL]", add_special_tokens=False).input_ids[0],
                "sam_ckpt_dir": self.sam_weights,
                "vision_tower": self.vision_tower,
                "use_mm_start_end": True,
            }
            for i in range(1, self.max_seg_num + 1):
                model_args[f"seg_token_idx_{i}"] = tokenizer(f"[SEG{i}]", add_special_tokens=False).input_ids[0]

            torch_dtype = torch.float16 if self.precision == "fp16" else torch.float32
            logger.info("Loading LISAForCausalLM from %s...", self.checkpoint_dir)
            model = LISAForCausalLM.from_pretrained(
                self.checkpoint_dir,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                **model_args,
            )
            model.resize_token_embeddings(len(tokenizer))
            model.to(device=self.device)
            model.eval()

            self._model = model
            self._tokenizer = tokenizer
            self._clip_processor = CLIPImageProcessor.from_pretrained(self.vision_tower)
            self._transform = ResizeLongestSide(self.image_size)
            self.status = "READY"
            return True
        except Exception as exc:
            self.status = "ERROR"
            raise ModelNotConfiguredError(f"Failed to load Nutrify LISA checkpoint: {exc}") from exc

    def analyze_image(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        if self._model is None:
            self.initialize()

        if image is None:
            raise ValueError("An image is required for Nutrify LISA inference.")

        import cv2
        import numpy as np
        import torch
        from PIL import Image

        from ml.lisa.model.llava.conversation import conv_templates
        from ml.lisa.model.llava.mm_utils import tokenizer_image_token

        if image.startswith("data:image"):
            image = image.split(",", 1)[1]
        raw_bytes = base64.b64decode(image)
        pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
        image_np = np.array(pil_img)
        orig_h, orig_w = image_np.shape[:2]

        clip_image = self._clip_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0].unsqueeze(0)
        clip_image = clip_image.to(self.device)

        image_sam = self._transform.apply_image(image_np)
        resize_sam_shape = image_sam.shape[:2]
        image_sam_tensor = torch.from_numpy(image_sam).permute(2, 0, 1).contiguous().unsqueeze(0).float()
        image_sam_tensor = image_sam_tensor.to(self.device)

        conv = conv_templates["llava_v1"].copy()
        conv.messages = []
        user_prompt = f"<image>\n{prompt}"
        conv.append_message(conv.roles[0], user_prompt)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(full_prompt, self._tokenizer, return_tensors="pt").unsqueeze(0).to(self.device)

        with torch.no_grad():
            output_ids, pred_masks, pred_nutrition = self._model.evaluate(
                clip_image,
                image_sam_tensor,
                input_ids,
                resize_sam_shape,
                orig_hw_list=[(orig_h, orig_w)],
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )

        generated_text = self._tokenizer.decode(output_ids[0], skip_special_tokens=False)
        num_masks = len(pred_masks) if pred_masks is not None else 0
        identities = parse_lisa_generated_food_text(generated_text, num_masks)

        results: List[RecognitionCandidate] = []
        for i, mask_tensor in enumerate(pred_masks or []):
            mask_np = mask_tensor[0].detach().cpu().numpy().astype("uint8")
            if mask_np.shape != (orig_h, orig_w):
                mask_np = cv2.resize(mask_np, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            area_px = int(mask_np.sum())
            total_px = orig_h * orig_w
            area_pct = round((area_px / total_px) * 100.0, 2) if total_px > 0 else 0.0

            poly = extract_polygon_from_mask(mask_np)
            rle_data = encode_rle_mask(mask_np)

            y_idx, x_idx = mask_np.nonzero()
            bbox = None
            if len(y_idx) > 0:
                bbox = BoundingBox(
                    ymin=round(float(y_idx.min()) / orig_h, 4),
                    xmin=round(float(x_idx.min()) / orig_w, 4),
                    ymax=round(float(y_idx.max()) / orig_h, 4),
                    xmax=round(float(x_idx.max()) / orig_w, 4),
                    format="normalized_0_1",
                )

            mask_dto = BoundingMask(
                mask_id=f"lisa_seg_{i + 1}",
                width=orig_w,
                height=orig_h,
                area_pixels=area_px,
                area_percentage=area_pct,
                bounding_box=bbox,
                polygon=poly,
                rle=rle_data,
                model_name="LISA-7B",
                prompt_type="multimodal",
            )

            identity = identities[i] if i < len(identities) else {}
            cid = identity.get("canonical_id", "unknown_food")
            dish_name = identity.get("name", f"Food Item {i + 1}")
            hindi_name = identity.get("hindi_name")
            conf = float(identity.get("confidence", 0.50))

            est_grams = None
            q_conf = None
            portion_src = None
            if pred_nutrition and "mass" in pred_nutrition and i < len(pred_nutrition["mass"]):
                mass_val = float(pred_nutrition["mass"][i])
                if mass_val > 0:
                    est_grams = round(mass_val, 1)
                    q_conf = 0.80
                    portion_src = "model_predicted"

            results.append(
                RecognitionCandidate(
                    canonical_id=cid,
                    name=dish_name,
                    hindi_name=hindi_name,
                    confidence=conf,
                    category=identity.get("category"),
                    cooking_method=identity.get("cooking_method"),
                    likely_ingredients=identity.get("likely_ingredients", []),
                    mask=mask_dto,
                    bounding_box=bbox,
                    estimated_grams=est_grams,
                    quantity_confidence=q_conf,
                    portion_source=portion_src,
                )
            )

        return results

    def get_status(self) -> Dict[str, Any]:
        return {
            "adapter_class": "NutrifyLisaAdapter",
            "status": self.status,
            "device": self.device,
            "precision": self.precision,
            "vision_tower": self.vision_tower,
            "checkpoint_dir": self.checkpoint_dir,
            "sam_weights": self.sam_weights,
            "is_checkpoint_configured": bool(self.checkpoint_dir and os.path.exists(self.checkpoint_dir)),
            "is_sam_weights_configured": bool(self.sam_weights and os.path.exists(self.sam_weights)),
        }

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        self._clip_processor = None
        self._transform = None
        self.status = "PREPARED_NOT_EXECUTED"
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# Nutrify alias preserving research attribution
NutrifyLisaAdapter = NutrifyLisaAdapter


# Backward-compatible alias
FoodLMMLisaAdapter = NutrifyLisaAdapter
