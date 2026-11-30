"""Segment Anything (SAM ViT-H) Adapter for Nutrify.

Wraps the in-repository original SAM ViT-H architecture (model/segment_anything)
used by the baseline Nutrify/LISA research framework.
Supports:
- Bounding-box prompt segmentation.
- Point prompt segmentation.
- Run-Length Encoding (RLE) and polygonal contour extraction.
- Original image coordinate mapping.
- Graceful hardware and checkpoint detection.
"""

from __future__ import annotations

import base64
import logging
import os
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

from nutrify.schemas import BoundingBox, BoundingMask
from .base import AdapterCapability, ModelNotConfiguredError, SegmentationAdapter
from .sam2_adapter import encode_rle_mask, extract_polygon_from_mask

logger = logging.getLogger(__name__)


class SAMViTHAdapter(SegmentationAdapter):
    """Adapter for the original in-repository Segment Anything ViT-H model."""

    capabilities = AdapterCapability(
        can_segment=True,
        requires_gpu=True,
        requires_checkpoint=True,
        supported_prompt_types=["box", "point"],
        supported_precisions=["float16", "float32"],
    )

    def __init__(self, weights_path: Optional[str] = None, device: str = "cuda"):
        self.weights_path = weights_path or os.getenv("SAM_WEIGHTS_PATH", "sam_vit_h_4b8939.pth")
        self.device = device
        self._predictor = None
        self._sam_model = None
        self.status = "PREPARED_NOT_EXECUTED"

    def initialize(self, force: bool = False) -> bool:
        """Loads SAM ViT-H checkpoint and initializes SamPredictor."""
        if self._predictor is not None and not force:
            return True

        try:
            import torch
        except ImportError as exc:
            self.status = "NOT_CONFIGURED"
            raise ModelNotConfiguredError("PyTorch is required for SAM ViT-H segmentation.") from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                "SAM ViT-H requires CUDA acceleration. No CUDA GPU detected on host machine. "
                "Status: PREPARED_NOT_EXECUTED. Execute on Google Colab or cloud GPU."
            )

        if not self.weights_path or not os.path.exists(self.weights_path):
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                f"SAM ViT-H checkpoint not found at '{self.weights_path}'. "
                "Download sam_vit_h_4b8939.pth (2.56GB) to execute SAM segmentation. "
                "Status: PREPARED_NOT_EXECUTED."
            )

        try:
            from ml.lisa.model.segment_anything import SamPredictor, build_sam_vit_h

            logger.info("Building SAM ViT-H from checkpoint: %s...", self.weights_path)
            self._sam_model = build_sam_vit_h(checkpoint=self.weights_path)
            self._sam_model.to(device=self.device)
            self._predictor = SamPredictor(self._sam_model)
            self.status = "READY"
            return True
        except Exception as exc:
            self.status = "ERROR"
            raise ModelNotConfiguredError(f"Failed to initialize SAM ViT-H: {exc}") from exc

    def _preprocess_image(self, image: Union[str, Any]) -> Tuple[Any, int, int]:
        """Preprocesses image input to RGB numpy array, height, width."""
        import numpy as np
        from PIL import Image

        if image is None:
            raise ValueError("Image input required for SAM segmentation.")

        if isinstance(image, str):
            clean_str = image.strip()
            if not clean_str:
                raise ValueError("Image string cannot be empty.")
            if os.path.exists(clean_str):
                pil_img = Image.open(clean_str).convert("RGB")
            else:
                if clean_str.startswith("data:image"):
                    clean_str = clean_str.split(",", 1)[1]
                raw_bytes = base64.b64decode(clean_str)
                pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        np_arr = np.array(pil_img)
        h, w = np_arr.shape[:2]
        return np_arr, h, w

    def segment_image(
        self,
        image: Optional[str],
        prompts: Optional[List[str]] = None,
        boxes: Optional[List[BoundingBox]] = None,
        points: Optional[List[Tuple[int, int]]] = None,
        point_labels: Optional[List[int]] = None,
    ) -> List[BoundingMask]:
        del prompts
        if self._predictor is None:
            self.initialize()

        import numpy as np

        image_np, img_h, img_w = self._preprocess_image(image)
        total_pixels = img_h * img_w
        self._predictor.set_image(image_np)

        masks_out: List[BoundingMask] = []

        # 1. Box prompts
        if boxes:
            for idx, b in enumerate(boxes):
                if b.format == "pixel":
                    box_px = np.array([b.xmin, b.ymin, b.xmax, b.ymax], dtype=np.float32)
                else:
                    box_px = np.array([b.xmin * img_w, b.ymin * img_h, b.xmax * img_w, b.ymax * img_h], dtype=np.float32)

                masks, scores, _ = self._predictor.predict(
                    box=box_px,
                    multimask_output=False,
                )
                bin_mask = masks[0].astype("uint8")
                area_px = int(bin_mask.sum())
                area_pct = round((area_px / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
                score_val = round(float(scores[0]), 4) if len(scores) > 0 else None

                masks_out.append(
                    BoundingMask(
                        mask_id=f"sam_vith_box_{idx + 1}",
                        width=img_w,
                        height=img_h,
                        area_pixels=area_px,
                        area_percentage=area_pct,
                        bounding_box=b,
                        polygon=extract_polygon_from_mask(bin_mask),
                        rle=encode_rle_mask(bin_mask),
                        model_name="SAM ViT-H",
                        model_checkpoint=os.path.basename(self.weights_path),
                        prompt_type="box",
                        confidence_score=score_val,
                    )
                )

        # 2. Point prompts
        elif points:
            pts_array = np.array(points, dtype=np.float32)
            lbls_array = np.array(point_labels if point_labels else [1] * len(points), dtype=np.int32)

            masks, scores, _ = self._predictor.predict(
                point_coords=pts_array,
                point_labels=lbls_array,
                multimask_output=False,
            )
            bin_mask = masks[0].astype("uint8")
            area_px = int(bin_mask.sum())
            area_pct = round((area_px / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
            score_val = round(float(scores[0]), 4) if len(scores) > 0 else None

            y_idx, x_idx = bin_mask.nonzero()
            bbox = None
            if len(y_idx) > 0:
                bbox = BoundingBox(
                    ymin=round(float(y_idx.min()) / img_h, 4),
                    xmin=round(float(x_idx.min()) / img_w, 4),
                    ymax=round(float(y_idx.max()) / img_h, 4),
                    xmax=round(float(x_idx.max()) / img_w, 4),
                    format="normalized_0_1",
                )

            masks_out.append(
                BoundingMask(
                    mask_id="sam_vith_point_1",
                    width=img_w,
                    height=img_h,
                    area_pixels=area_px,
                    area_percentage=area_pct,
                    bounding_box=bbox,
                    polygon=extract_polygon_from_mask(bin_mask),
                    rle=encode_rle_mask(bin_mask),
                    model_name="SAM ViT-H",
                    model_checkpoint=os.path.basename(self.weights_path),
                    prompt_type="point",
                    confidence_score=score_val,
                )
            )

        return masks_out

    def get_status(self) -> Dict[str, Any]:
        return {
            "adapter_class": "SAMViTHAdapter",
            "status": self.status,
            "device": self.device,
            "weights_path": self.weights_path,
            "checkpoint_exists": bool(self.weights_path and os.path.exists(self.weights_path)),
            "capabilities": {
                "can_segment": self.capabilities.can_segment,
                "supported_prompt_types": self.capabilities.supported_prompt_types,
                "requires_gpu": self.capabilities.requires_gpu,
            },
        }

    def close(self) -> None:
        self._predictor = None
        self._sam_model = None
        self.status = "PREPARED_NOT_EXECUTED"
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

