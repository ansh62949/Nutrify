"""Unified Abstract Contracts and Capability Interfaces for Nutrify Adapters.

Provides:
- BaseAdapter: Root lifecycle contract with explicit capability metadata.
- VisionLanguageAdapter: Multimodal understanding, recognition, and reasoning.
- SegmentationAdapter: Image segmentation and mask generation (SAM ViT-H, SAM 2).
- EmbeddingAdapter: Multimodal image and text embedding vectors (CLIP).
- Standard exception hierarchy (ModelAdapterError, ModelNotConfiguredError).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from nutrify.schemas import BoundingBox, BoundingMask, RecognitionCandidate


class ModelAdapterError(RuntimeError):
    """Raised when an inference adapter encounters a runtime execution error."""


class ModelNotConfiguredError(ModelAdapterError):
    """Raised when required model checkpoints, weights, or GPU acceleration are absent."""


@dataclass
class AdapterCapability:
    """Explicit capability metadata exposed by an adapter."""
    can_analyze: bool = False
    can_segment: bool = False
    can_embed: bool = False
    requires_gpu: bool = False
    requires_checkpoint: bool = False
    supported_prompt_types: List[str] = field(default_factory=list)
    supported_precisions: List[str] = field(default_factory=lambda: ["fp32"])


class BaseAdapter(ABC):
    """Root contract for all Nutrify model adapters.

    Unified lifecycle methods:
    - initialize(): Prepares resources, checks checkpoints and devices.
    - get_status(): Returns operational health and readiness metadata.
    - close(): Releases hardware memory and cleans up resources.
    """

    capabilities: AdapterCapability = AdapterCapability()
    status: str = "UNINITIALIZED"  # "READY", "PREPARED_NOT_EXECUTED", "NOT_CONFIGURED", "ERROR"

    def initialize(self, force: bool = False) -> bool:
        """Initialize models, weights, or connections. Return True if ready."""
        del force
        return True

    def get_status(self) -> Dict[str, Any]:
        """Expose explicit adapter readiness and device configuration."""
        return {
            "adapter_class": self.__class__.__name__,
            "status": self.status,
            "capabilities": {
                "can_analyze": self.capabilities.can_analyze,
                "can_segment": self.capabilities.can_segment,
                "can_embed": self.capabilities.can_embed,
                "requires_gpu": self.capabilities.requires_gpu,
                "requires_checkpoint": self.capabilities.requires_checkpoint,
            },
        }

    def close(self) -> None:
        """Release GPU memory, file handles, or network sessions."""
        pass


class VisionLanguageAdapter(BaseAdapter):
    """Contract for multimodal understanding, recognition, and reasoning."""

    capabilities = AdapterCapability(can_analyze=True)

    @abstractmethod
    def analyze_image(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        """Analyze an image (base64, URL, or filepath) and return recognized food candidates."""
        raise NotImplementedError

    def analyze(self, image: Optional[str], prompt: str) -> List[RecognitionCandidate]:
        """Backward-compatible alias for analyze_image."""
        return self.analyze_image(image, prompt)


class SegmentationAdapter(BaseAdapter):
    """Contract for image segmentation and multi-mask generation."""

    capabilities = AdapterCapability(
        can_segment=True,
        supported_prompt_types=["box", "point", "automatic"],
    )

    @abstractmethod
    def segment_image(
        self,
        image: Optional[str],
        prompts: Optional[List[str]] = None,
        boxes: Optional[List[BoundingBox]] = None,
        points: Optional[List[Tuple[int, int]]] = None,
    ) -> List[BoundingMask]:
        """Generate segmentation masks given an image and optional prompt priors."""
        raise NotImplementedError

    def segment(
        self,
        image: Optional[str],
        prompts: Optional[List[str]] = None,
        boxes: Optional[List[BoundingBox]] = None,
        points: Optional[List[Tuple[int, int]]] = None,
    ) -> List[BoundingMask]:
        """Backward-compatible alias for segment_image."""
        return self.segment_image(image, prompts=prompts, boxes=boxes, points=points)


class EmbeddingAdapter(BaseAdapter):
    """Contract for multimodal image and text embedding representations."""

    capabilities = AdapterCapability(can_embed=True)

    @abstractmethod
    def encode_image(self, image: Any) -> Any:
        """Encode image into a normalized feature embedding vector."""
        raise NotImplementedError

    @abstractmethod
    def encode_text(self, texts: Union[str, List[str]]) -> Any:
        """Encode text or list of texts into normalized feature embedding vectors."""
        raise NotImplementedError

