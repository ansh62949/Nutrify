"""Official SAM 2 (Segment Anything Model 2) Adapter for Nutrify.

Integrates Meta's SAM 2 (Apache 2.0) architecture for hierarchical vision transformer
image segmentation, supporting:
1. Point-prompted segmentation (single or multi-point foreground/background).
2. Bounding-box prompted segmentation (normalized or absolute pixel coordinates).
3. Automatic whole-image mask generation (SAM2AutomaticMaskGenerator).
4. Run-Length Encoding (RLE) and polygonal boundary serialization.
5. Exact IoU confidence scores directly from SAM 2's mask quality prediction head.
6. Original image coordinate preservation and non-destructive aspect ratio mapping.
7. Explicit lifecycle management (initialize, segment, get_status, close).

Strict Policy:
- Does not invent food identities from masks (SAM 2 produces geometry; semantic identity is attributed via VLM or taxonomy).
- Does not fabricate segmentation confidence; uses model-predicted IoU score.
- Reports status as PREPARED_NOT_EXECUTED when weights or CUDA hardware are missing.
"""

from __future__ import annotations

import base64
import logging
import os
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

from nutrify.schemas import BoundingBox, BoundingMask
from .base import AdapterCapability, ModelAdapterError, ModelNotConfiguredError, SegmentationAdapter

logger = logging.getLogger(__name__)


def extract_polygon_from_mask(binary_mask: Any, max_points: int = 36) -> List[List[float]]:
    """Extracts a closed polygonal boundary [[x1, y1], [x2, y2], ...] from a 2D binary mask."""
    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None

    if cv2 is not None:
        contours, _ = cv2.findContours(binary_mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            epsilon = 0.012 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            points = approx.reshape(-1, 2).tolist()
            if len(points) > max_points:
                step = max(1, len(points) // max_points)
                points = points[::step]
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in points]

    y_idx, x_idx = binary_mask.nonzero()
    if len(y_idx) == 0:
        return []
    ymin, ymax = float(y_idx.min()), float(y_idx.max())
    xmin, xmax = float(x_idx.min()), float(x_idx.max())
    return [
        [round(xmin, 1), round(ymin, 1)],
        [round(xmax, 1), round(ymin, 1)],
        [round(xmax, 1), round(ymax, 1)],
        [round(xmin, 1), round(ymax, 1)],
    ]


def encode_rle_mask(binary_mask: Any) -> Dict[str, Any]:
    """Generates a serializable COCO-compatible run-length encoding (RLE) dict."""
    h, w = binary_mask.shape[:2]
    try:
        from pycocotools import mask as mask_utils  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        mask_utils = None

    if mask_utils is not None:
        rle = mask_utils.encode(np.asfortranarray(binary_mask.astype("uint8")))
        if isinstance(rle.get("counts"), bytes):
            rle["counts"] = rle["counts"].decode("utf-8")
        return rle

    flat = binary_mask.flatten()
    if len(flat) == 0:
        return {"size": [h, w], "counts": []}
    runs = []
    cur_val = int(flat[0])
    cur_len = 1
    for val in flat[1:]:
        v = int(val)
        if v == cur_val:
            cur_len += 1
        else:
            runs.append(cur_len)
            cur_val = v
            cur_len = 1
    runs.append(cur_len)
    return {"size": [h, w], "counts": runs}


class SAM2Adapter(SegmentationAdapter):
    """Adapter for official Meta SAM 2 (Segment Anything 2) models.

    Compatible with SAM 2.1 Hiera checkpoints:
    - sam2.1_hiera_tiny.pt
    - sam2.1_hiera_small.pt
    - sam2.1_hiera_base_plus.pt
    - sam2.1_hiera_large.pt
    """

    capabilities = AdapterCapability(
        can_segment=True,
        requires_gpu=True,
        requires_checkpoint=True,
        supported_prompt_types=["box", "point", "automatic"],
        supported_precisions=["bfloat16", "float16", "float32"],
    )

    def __init__(
        self,
        model_cfg: str = "sam2.1_hiera_l.yaml",
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        apply_postprocessing: bool = True,
        multimask_output: bool = False,
    ):
        self.model_cfg = model_cfg
        self.checkpoint_path = checkpoint_path or os.getenv("SAM2_CHECKPOINT_PATH", "sam2.1_hiera_large.pt")
        self.device = device
        self.apply_postprocessing = apply_postprocessing
        self.multimask_output = multimask_output

        self._predictor = None
        self._mask_generator = None
        self._model = None
        self.status = "PREPARED_NOT_EXECUTED"

    def initialize(self, force: bool = False) -> bool:
        """Attempt to load SAM 2 model and predictor into configured device.

        Raises ModelNotConfiguredError if PyTorch, CUDA, or weights are unavailable.
        """
        if self._predictor is not None and not force:
            return True

        try:
            import torch
        except ImportError as exc:
            self.status = "NOT_CONFIGURED"
            raise ModelNotConfiguredError(
                "PyTorch is required for SAM 2 segmentation. "
                "Install torch with CUDA or run on Google Colab."
            ) from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                "SAM 2 requires CUDA acceleration for efficient image embeddings. "
                "No CUDA GPU detected on host machine. "
                "Status: PREPARED_NOT_EXECUTED. Execute on Google Colab or cloud GPU."
            )

        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            self.status = "PREPARED_NOT_EXECUTED"
            raise ModelNotConfiguredError(
                f"SAM 2 checkpoint not found at '{self.checkpoint_path}'. "
                f"Download {self.model_cfg} weights to execute real SAM 2 segmentation. "
                "Status: PREPARED_NOT_EXECUTED."
            )

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            logger.info("Building SAM 2 model: config=%s, checkpoint=%s...", self.model_cfg, self.checkpoint_path)
            self._model = build_sam2(self.model_cfg, self.checkpoint_path, device=self.device)
            self._predictor = SAM2ImagePredictor(self._model)
            self.status = "READY"
            return True
        except Exception as exc:
            self.status = "ERROR"
            raise ModelNotConfiguredError(f"Failed to initialize official SAM 2: {exc}") from exc

    def _preprocess_image(self, image: Union[str, Any]) -> Tuple[Any, int, int]:
        """Decode and validate image input, returning (numpy_rgb_array, height, width)."""
        import numpy as np
        from PIL import Image

        if image is None:
            raise ValueError("Image input required for SAM 2 segmentation.")

        if isinstance(image, str):
            clean_str = image.strip()
            if not clean_str:
                raise ValueError("Image string cannot be empty.")
            if os.path.exists(clean_str):
                pil_img = Image.open(clean_str).convert("RGB")
            else:
                if clean_str.startswith("data:image"):
                    clean_str = clean_str.split(",", 1)[1]
                try:
                    raw_bytes = base64.b64decode(clean_str)
                    pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                except Exception as exc:
                    raise ValueError(f"Invalid base64 or file path for image input: {exc}") from exc
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type for SAM 2: {type(image)}")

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
        """Execute SAM 2 segmentation using bounding boxes, points, or automatic mode."""
        del prompts
        if self._predictor is None:
            self.initialize()

        import numpy as np

        image_np, img_h, img_w = self._preprocess_image(image)
        total_pixels = img_h * img_w
        self._predictor.set_image(image_np)

        masks_out: List[BoundingMask] = []

        # 1. Bounding-Box Prompted Segmentation
        if boxes:
            for idx, b in enumerate(boxes):
                if b.format == "pixel":
                    box_px = np.array([b.xmin, b.ymin, b.xmax, b.ymax], dtype=np.float32)
                else:
                    box_px = np.array([b.xmin * img_w, b.ymin * img_h, b.xmax * img_w, b.ymax * img_h], dtype=np.float32)

                masks, scores, _ = self._predictor.predict(
                    box=box_px,
                    multimask_output=self.multimask_output,
                )
                for candidate_idx, mask in enumerate(masks):
                    bin_mask = (mask > 0.0).astype("uint8")
                    area_px = int(bin_mask.sum())
                    area_pct = round((area_px / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
                    score_val = round(float(scores[candidate_idx]), 4) if candidate_idx < len(scores) else None

                    masks_out.append(
                        BoundingMask(
                            mask_id=f"sam2_box_{idx + 1}_candidate_{candidate_idx + 1}",
                            width=img_w,
                            height=img_h,
                            area_pixels=area_px,
                            area_percentage=area_pct,
                            bounding_box=b,
                            polygon=extract_polygon_from_mask(bin_mask),
                            rle=encode_rle_mask(bin_mask),
                            model_name="SAM 2",
                            model_checkpoint=os.path.basename(self.checkpoint_path),
                            prompt_type="box",
                            confidence_score=score_val,
                            metadata={
                                "model_cfg": self.model_cfg,
                                "multimask_output": self.multimask_output,
                                "candidate_index": candidate_idx,
                                "predicted_iou": score_val,
                            },
                        )
                    )

        # 2. Point Prompted Segmentation
        elif points:
            pts_array = np.array(points, dtype=np.float32)
            lbls_array = np.array(point_labels if point_labels else [1] * len(points), dtype=np.int32)

            masks, scores, _ = self._predictor.predict(
                point_coords=pts_array,
                point_labels=lbls_array,
                multimask_output=self.multimask_output,
            )
            for candidate_idx, mask in enumerate(masks):
                bin_mask = (mask > 0.0).astype("uint8")
                area_px = int(bin_mask.sum())
                area_pct = round((area_px / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
                score_val = round(float(scores[candidate_idx]), 4) if candidate_idx < len(scores) else None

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
                        mask_id=f"sam2_point_candidate_{candidate_idx + 1}",
                        width=img_w,
                        height=img_h,
                        area_pixels=area_px,
                        area_percentage=area_pct,
                        bounding_box=bbox,
                        polygon=extract_polygon_from_mask(bin_mask),
                        rle=encode_rle_mask(bin_mask),
                        model_name="SAM 2",
                        model_checkpoint=os.path.basename(self.checkpoint_path),
                        prompt_type="point",
                        confidence_score=score_val,
                        metadata={
                            "points_count": len(points),
                            "candidate_index": candidate_idx,
                            "predicted_iou": score_val,
                        },
                    )
                )

        # 3. Automatic Mask Generation (when no prompt provided)
        else:
            try:
                from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
                if self._mask_generator is None:
                    self._mask_generator = SAM2AutomaticMaskGenerator(self._model)
                auto_masks = self._mask_generator.generate(image_np)

                for idx, am in enumerate(auto_masks):
                    seg = am["segmentation"].astype("uint8")
                    area_px = int(am.get("area", seg.sum()))
                    area_pct = round((area_px / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
                    iou_val = round(float(am.get("predicted_iou", 0.0)), 4)

                    x, y, w, h = am.get("bbox", [0, 0, img_w, img_h])
                    bbox = BoundingBox(
                        ymin=round(float(y) / img_h, 4),
                        xmin=round(float(x) / img_w, 4),
                        ymax=round(float(y + h) / img_h, 4),
                        xmax=round(float(x + w) / img_w, 4),
                        format="normalized_0_1",
                    )

                    masks_out.append(
                        BoundingMask(
                            mask_id=f"sam2_auto_{idx + 1}",
                            width=img_w,
                            height=img_h,
                            area_pixels=area_px,
                            area_percentage=area_pct,
                            bounding_box=bbox,
                            polygon=extract_polygon_from_mask(seg),
                            rle=encode_rle_mask(seg),
                            model_name="SAM 2",
                            model_checkpoint=os.path.basename(self.checkpoint_path),
                            prompt_type="automatic",
                            confidence_score=iou_val,
                            metadata={
                                "stability_score": round(float(am.get("stability_score", 0.0)), 4),
                                "predicted_iou": iou_val,
                            },
                        )
                    )
            except Exception as exc:
                raise ModelAdapterError(f"Automatic mask generation failed: {exc}") from exc

        return masks_out

    def get_status(self) -> Dict[str, Any]:
        """Return operational readiness and checkpoint state."""
        return {
            "adapter_class": "SAM2Adapter",
            "status": self.status,
            "device": self.device,
            "model_cfg": self.model_cfg,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_exists": bool(self.checkpoint_path and os.path.exists(self.checkpoint_path)),
            "capabilities": {
                "can_segment": self.capabilities.can_segment,
                "supported_prompt_types": self.capabilities.supported_prompt_types,
                "requires_gpu": self.capabilities.requires_gpu,
            },
        }

    def close(self) -> None:
        """Release predictor, model, and free CUDA memory."""
        self._predictor = None
        self._mask_generator = None
        self._model = None
        self.status = "PREPARED_NOT_EXECUTED"

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

