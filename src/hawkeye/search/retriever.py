"""Stage 1 Bi-Encoder Retriever using CLIP + ChromaDB (Phase 3)."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.store.chroma_store import ChromaStore, SegmentRecord

logger = logging.getLogger(__name__)


class Retriever:
    """Encodes natural-language or image queries with CLIP and searches ChromaDB."""

    def __init__(
        self,
        encoder: ClipEncoder | None = None,
        store: ChromaStore | None = None,
    ) -> None:
        self.encoder = encoder or ClipEncoder()
        self.store = store or ChromaStore()

    def search_text(
        self,
        query: str,
        k: int = CONFIG.retrieve_top_k,
        pooling: str = CONFIG.default_pooling,
        video_filter: str | None = None,
    ) -> list[SegmentRecord]:
        """Search indexed video segments using a natural-language text query."""
        q_vec = self.encoder.encode_text(query)
        return self.store.query(q_vec, k=k, pooling=pooling, video_filter=video_filter)

    def search_image(
        self,
        image: Image.Image | str | Path,
        k: int = CONFIG.retrieve_top_k,
        pooling: str = CONFIG.default_pooling,
        video_filter: str | None = None,
    ) -> list[SegmentRecord]:
        """Search indexed video segments using a reference image."""
        q_vecs = self.encoder.encode_images([image])
        return self.store.query(q_vecs[0], k=k, pooling=pooling, video_filter=video_filter)


def format_timestamp(seconds: float) -> str:
    """Format seconds as `HH:MM:SS`."""
    total_sec = max(0, int(round(seconds)))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"
