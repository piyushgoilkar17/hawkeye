"""Central configuration for HawkEye."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HawkEyeConfig:
    """Centralized configuration parameters for the HawkEye pipeline."""

    # Paths
    raw_videos_dir: Path = Path(os.getenv("HAWKEYE_RAW_DIR", "data/raw"))
    frames_dir: Path = Path(os.getenv("HAWKEYE_FRAMES_DIR", "data/frames"))
    clips_dir: Path = Path(os.getenv("HAWKEYE_CLIPS_DIR", "data/clips"))
    chroma_dir: Path = Path(os.getenv("HAWKEYE_CHROMA_DIR", "data/chroma_db"))

    # Phase 1: Segmentation & Frame Extraction
    segment_length: float = float(os.getenv("HAWKEYE_SEGMENT_LENGTH", "5.0"))
    sample_fps: float = float(os.getenv("HAWKEYE_SAMPLE_FPS", "1.0"))

    # Phase 2: CLIP Embeddings
    clip_model_name: str = os.getenv("HAWKEYE_CLIP_MODEL", "openai/clip-vit-base-patch32")
    clip_batch_size: int = int(os.getenv("HAWKEYE_CLIP_BATCH_SIZE", "16"))

    # Phase 3: ChromaDB Vector Store
    collection_mean: str = "segments_mean"
    collection_frames: str = "segments_frames"
    default_pooling: str = os.getenv("HAWKEYE_POOLING", "mean")  # "mean" or "max_frame"
    retrieve_top_k: int = int(os.getenv("HAWKEYE_RETRIEVE_TOP_K", "50"))

    # Phase 4: VLM Reranker
    rerank_top_n: int = int(os.getenv("HAWKEYE_RERANK_TOP_N", "10"))
    vlm_backend: str = os.getenv("HAWKEYE_VLM_BACKEND", "auto")  # "gemini", "openai", "qwen", "clip_prompt", "auto"
    vlm_model_name: str = os.getenv("HAWKEYE_VLM_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
    vlm_timeout_sec: float = float(os.getenv("HAWKEYE_VLM_TIMEOUT", "15.0"))
    vlm_max_frames: int = int(os.getenv("HAWKEYE_VLM_MAX_FRAMES", "3"))

    # Phase 5: Clip Cutting
    clip_padding_sec: float = float(os.getenv("HAWKEYE_CLIP_PAD", "4.0"))
    clip_reencode: bool = os.getenv("HAWKEYE_CLIP_REENCODE", "false").lower() == "true"


CONFIG = HawkEyeConfig()

