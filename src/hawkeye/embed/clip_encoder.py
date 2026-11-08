"""CLIP image and text encoder (Phase 2)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from hawkeye.config import CONFIG

logger = logging.getLogger(__name__)


def detect_device() -> str:
    """Auto-detect the best available compute device (cuda -> mps -> cpu)."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D array of vectors along the last axis.

    Normalizing to unit length makes dot product equal to cosine similarity.
    """
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class ClipEncoder:
    """Wraps Hugging Face CLIPModel & CLIPProcessor for batched image and text embeddings."""

    def __init__(
        self,
        model_name: str = CONFIG.clip_model_name,
        device: str | None = None,
        batch_size: int = CONFIG.clip_batch_size,
    ) -> None:
        self.model_name = model_name
        self.device = device or detect_device()
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        """Lazily load CLIP model and processor on first use."""
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import CLIPModel, CLIPProcessor

        cache_dir = Path("data/hf_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_only = any(cache_dir.glob("models--*"))

        logger.info("Loading CLIP model '%s' on device '%s'...", self.model_name, self.device)
        try:
            self._processor = CLIPProcessor.from_pretrained(
                self.model_name,
                cache_dir=str(cache_dir),
                local_files_only=local_only,
            )
            self._model = CLIPModel.from_pretrained(
                self.model_name,
                cache_dir=str(cache_dir),
                local_files_only=local_only,
            ).to(self.device)
        except Exception:
            self._processor = CLIPProcessor.from_pretrained(
                self.model_name,
                cache_dir=str(cache_dir),
            )
            self._model = CLIPModel.from_pretrained(
                self.model_name,
                cache_dir=str(cache_dir),
            ).to(self.device)
        self._model.eval()
        torch.set_grad_enabled(False)

    def encode_images(self, images: Sequence[Image.Image | str | Path]) -> np.ndarray:
        """Encode a list of PIL Images (or image file paths) into L2-normalized vectors.

        Args:
            images: Sequence of PIL.Image objects or paths to image files.

        Returns:
            2D numpy array of shape `(len(images), embedding_dim)` with unit L2 norm.
        """
        if not images:
            return np.empty((0, 512), dtype=np.float32)

        self._ensure_loaded()
        import torch

        pil_images: list[Image.Image] = []
        for img in images:
            if isinstance(img, (str, Path)):
                with Image.open(img) as opened:
                    pil_images.append(opened.convert("RGB"))
            elif isinstance(img, Image.Image):
                pil_images.append(img.convert("RGB"))
            else:
                raise TypeError(f"Unsupported image type: {type(img)}")

        all_batches: list[np.ndarray] = []
        for idx in range(0, len(pil_images), self.batch_size):
            batch = pil_images[idx : idx + self.batch_size]
            inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                features = self._model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    # Handle BaseModelOutputWithPooling in newer transformers
                    features = getattr(features, "pooler_output", features[0])
            vec = features.detach().cpu().numpy().astype(np.float32)
            all_batches.append(l2_normalize(vec))

        return np.vstack(all_batches)

    def encode_text(self, text: str | Sequence[str]) -> np.ndarray:
        """Encode a single text query or sequence of strings into L2-normalized vector(s).

        Args:
            text: A query string or sequence of query strings.

        Returns:
            1D numpy array of shape `(embedding_dim,)` if input is a single string,
            or 2D numpy array of shape `(len(text), embedding_dim)` if input is a sequence.
        """
        self._ensure_loaded()
        import torch

        single_input = isinstance(text, str)
        texts = [text] if single_input else list(text)
        if not texts:
            return np.empty((0, 512), dtype=np.float32)

        inputs = self._processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
            if not isinstance(features, torch.Tensor):
                features = getattr(features, "pooler_output", features[0])

        vecs = l2_normalize(features.detach().cpu().numpy().astype(np.float32))
        return vecs[0] if single_input else vecs

