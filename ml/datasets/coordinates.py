"""Coordinate Transformations for Multimodal Food Datasets and Annotations.

Standardizes coordinate systems across:
1. Raw Original Images: Variable aspect ratio photographic captures (e.g. 1706x1280, 512x384).
2. Model Canvas: Standardized square canvas dimensions (e.g. 640x640 or 1024x1024) used for VLM/SAM inputs.
3. Normalized Coordinates: Unit interval [0.0, 1.0] used in bounding boxes (ymin, xmin, ymax, xmax).
4. Absolute Pixel Coordinates: Integer or float pixel positions in image or canvas space.

Prevents annotation misalignment when transitioning between training preprocessing and raw photo evaluation.
"""

from __future__ import annotations

from typing import List, Literal, Tuple

from nutrify.schemas import BoundingBox


def canvas_to_original(
    coordinates: List[List[float]],
    canvas_size: Tuple[int, int] = (640, 640),
    original_size: Tuple[int, int] = (1706, 1280),
    mode: Literal["stretch", "letterbox"] = "stretch",
) -> List[List[float]]:
    """Transform polygon points [[x1, y1], [x2, y2], ...] from canvas space to original image space.
    
    Args:
        coordinates: List of [x, y] coordinates in canvas pixel space.
        canvas_size: (canvas_width, canvas_height), default (640, 640).
        original_size: (orig_width, orig_height).
        mode: "stretch" (direct anisotropic scaling) or "letterbox" (aspect-ratio preserving with padding).
    """
    cw, ch = canvas_size
    ow, oh = original_size
    if cw <= 0 or ch <= 0 or ow <= 0 or oh <= 0:
        raise ValueError("Canvas and original dimensions must be positive non-zero integers.")

    transformed: List[List[float]] = []

    if mode == "stretch":
        scale_x = ow / float(cw)
        scale_y = oh / float(ch)
        for pt in coordinates:
            transformed.append([round(pt[0] * scale_x, 1), round(pt[1] * scale_y, 1)])

    elif mode == "letterbox":
        # Aspect-ratio preserving scaling with black border padding
        scale = min(cw / float(ow), ch / float(oh))
        new_w, new_h = ow * scale, oh * scale
        pad_x = (cw - new_w) / 2.0
        pad_y = (ch - new_h) / 2.0

        for pt in coordinates:
            unpad_x = pt[0] - pad_x
            unpad_y = pt[1] - pad_y
            orig_x = max(0.0, min(float(ow), unpad_x / scale))
            orig_y = max(0.0, min(float(oh), unpad_y / scale))
            transformed.append([round(orig_x, 1), round(orig_y, 1)])

    return transformed


def original_to_canvas(
    coordinates: List[List[float]],
    original_size: Tuple[int, int],
    canvas_size: Tuple[int, int] = (640, 640),
    mode: Literal["stretch", "letterbox"] = "stretch",
) -> List[List[float]]:
    """Transform polygon points from original image space to model canvas space."""
    ow, oh = original_size
    cw, ch = canvas_size

    transformed: List[List[float]] = []

    if mode == "stretch":
        scale_x = cw / float(ow)
        scale_y = ch / float(oh)
        for pt in coordinates:
            transformed.append([round(pt[0] * scale_x, 1), round(pt[1] * scale_y, 1)])

    elif mode == "letterbox":
        scale = min(cw / float(ow), ch / float(oh))
        new_w, new_h = ow * scale, oh * scale
        pad_x = (cw - new_w) / 2.0
        pad_y = (ch - new_h) / 2.0

        for pt in coordinates:
            canv_x = (pt[0] * scale) + pad_x
            canv_y = (pt[1] * scale) + pad_y
            transformed.append([round(canv_x, 1), round(canv_y, 1)])

    return transformed


def bbox_canvas_to_original(
    bbox: BoundingBox,
    canvas_size: Tuple[int, int] = (640, 640),
    original_size: Tuple[int, int] = (1706, 1280),
    mode: Literal["stretch", "letterbox"] = "stretch",
) -> BoundingBox:
    """Transform bounding box from canvas space to original image space."""
    if bbox.format == "normalized_0_1":
        # Normalized coordinates are scale-invariant under stretch mode
        if mode == "stretch":
            return bbox.model_copy() if hasattr(bbox, "model_copy") else BoundingBox(**bbox.dict())

        # If letterboxed, normalize to unpadded viewport
        cw, ch = canvas_size
        ow, oh = original_size
        scale = min(cw / float(ow), ch / float(oh))
        pad_x_norm = ((cw - (ow * scale)) / 2.0) / float(cw)
        pad_y_norm = ((ch - (oh * scale)) / 2.0) / float(ch)
        scale_x_norm = (ow * scale) / float(cw)
        scale_y_norm = (oh * scale) / float(ch)

        xmin = max(0.0, min(1.0, (bbox.xmin - pad_x_norm) / scale_x_norm))
        xmax = max(0.0, min(1.0, (bbox.xmax - pad_x_norm) / scale_x_norm))
        ymin = max(0.0, min(1.0, (bbox.ymin - pad_y_norm) / scale_y_norm))
        ymax = max(0.0, min(1.0, (bbox.ymax - pad_y_norm) / scale_y_norm))
        return BoundingBox(ymin=round(ymin, 4), xmin=round(xmin, 4), ymax=round(ymax, 4), xmax=round(xmax, 4))

    # Pixel coordinates
    pts = [[bbox.xmin, bbox.ymin], [bbox.xmax, bbox.ymax]]
    mapped = canvas_to_original(pts, canvas_size=canvas_size, original_size=original_size, mode=mode)
    return BoundingBox(
        ymin=round(min(mapped[0][1], mapped[1][1]), 1),
        xmin=round(min(mapped[0][0], mapped[1][0]), 1),
        ymax=round(max(mapped[0][1], mapped[1][1]), 1),
        xmax=round(max(mapped[0][0], mapped[1][0]), 1),
        format="pixel",
    )

