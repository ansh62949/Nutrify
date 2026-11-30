"""CLIP ViT-L/14 Embedding and Zero-Shot Classification Adapter for Nutrify.

Uses OpenAI's CLIP ViT-L/14 (openai/clip-vit-large-patch14) vision tower:
1. Normalizes image and text feature embeddings to unit hypersphere ($L_2$ norm = 1.0).
2. Computes cosine similarity via dot product.
3. Provides zero-shot candidate retrieval across 70+ Indian taxonomy dishes.

Statistical Transparency Note:
Softmax-transformed logit similarities represent relative ranking scores over the candidate
hypothesis set, not calibrated Bayesian posterior probabilities.
"""

from __future__ import annotations

import base64
import logging
import os
from io import BytesIO
from typing import Any, Dict, List, Optional, Union

from nutrify.taxonomy import INDIAN_FOOD_TAXONOMY, resolve_food
from .base import AdapterCapability, EmbeddingAdapter, ModelNotConfiguredError

logger = logging.getLogger(__name__)


class CLIPEmbeddingAdapter(EmbeddingAdapter):
    """CLIP ViT-L/14 multimodal embedding and zero-shot ranking adapter."""

    capabilities = AdapterCapability(
        can_embed=True,
        requires_checkpoint=False,
        supported_precisions=["float16", "float32"],
    )

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self.status = "UNINITIALIZED"

    def initialize(self, force: bool = False) -> bool:
        """Loads pretrained CLIP model and processor from HuggingFace cache."""
        if self._model is not None and not force:
            return True

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            self.status = "NOT_CONFIGURED"
            raise ModelNotConfiguredError(
                "PyTorch and HuggingFace transformers are required for CLIP embeddings."
            ) from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested for CLIP but unavailable. Falling back to CPU.")
            self.device = "cpu"

        try:
            logger.info("Loading CLIP model and processor from %s on %s...", self.model_name, self.device)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model.eval()
            self.status = "READY"
            return True
        except Exception as exc:
            self.status = "ERROR"
            raise ModelNotConfiguredError(f"Failed to load CLIP model '{self.model_name}': {exc}") from exc

    def encode_image(self, image: Any) -> Any:
        """Encode image into an L2-normalized feature embedding vector."""
        if self._model is None:
            self.initialize()

        import numpy as np
        import torch
        from PIL import Image

        if isinstance(image, str):
            clean_str = image.strip()
            if os.path.exists(clean_str):
                pil_img = Image.open(clean_str).convert("RGB")
            else:
                if clean_str.startswith("data:image"):
                    clean_str = clean_str.split(",", 1)[1]
                raw_bytes = base64.b64decode(clean_str)
                pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self._model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy()[0]

    def encode_text(self, texts: Union[str, List[str]]) -> Any:
        """Encode text or list of texts into normalized embedding vectors."""
        if self._model is None:
            self.initialize()

        import torch

        if isinstance(texts, str):
            texts = [texts]

        inputs = self._processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            return text_features.cpu().numpy()

    def similarity(self, image: Any, texts: Union[str, List[str]]) -> Any:
        """Compute cosine similarity between an image and text descriptions."""
        import numpy as np

        img_emb = self.encode_image(image)
        txt_emb = self.encode_text(texts)
        return np.dot(txt_emb, img_emb)

    def classify_dish(
        self,
        image: Any,
        candidate_labels: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Zero-shot rank candidate Indian dishes.

        Returns relative softmax ranking score and raw cosine similarity.
        """
        import numpy as np

        labels = candidate_labels or [f.english_name for f in INDIAN_FOOD_TAXONOMY]
        prompt_templates = [f"a photo of {label}, an authentic Indian dish" for label in labels]

        similarities = self.similarity(image, prompt_templates)

        # Temperature-scaled logit transformation (standard CLIP scale ~100)
        exp_sim = np.exp(similarities * 50.0)
        probs = exp_sim / np.sum(exp_sim)

        top_indices = np.argsort(probs)[::-1][:top_k]
        results = []
        for idx in top_indices:
            label = labels[idx]
            resolved = resolve_food(label)
            results.append({
                "canonical_id": resolved.canonical_id if resolved else label.casefold().replace(" ", "_"),
                "dish_name": label,
                "ranking_score": round(float(probs[idx]), 4),
                "confidence": round(float(probs[idx]), 4),
                "raw_cosine_similarity": round(float(similarities[idx]), 4),
            })
        return results

    def get_status(self) -> Dict[str, Any]:
        return {
            "adapter_class": "CLIPEmbeddingAdapter",
            "status": self.status,
            "device": self.device,
            "model_name": self.model_name,
            "is_loaded": self._model is not None,
        }

    def close(self) -> None:
        self._model = None
        self._processor = None
        self.status = "UNINITIALIZED"

