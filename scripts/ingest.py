"""Batch video ingestion CLI (Phase 3).

Loops over videos in `data/raw/`:
  1. Computes 5-second logical segments (`segmenter.py`)
  2. Extracts 1 frame/sec per segment (`frames.py`)
  3. Computes L2-normalized CLIP image embeddings (`clip_encoder.py`)
  4. Stores both mean-pooled and per-frame vectors in ChromaDB (`chroma_store.py`)
  5. Skips videos that are already indexed unless `--force` is specified.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from tqdm import tqdm

from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.ingest.frames import extract_frames
from hawkeye.ingest.segmenter import get_duration, make_segments
from hawkeye.store.chroma_store import ChromaStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hawkeye.ingest")

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def ingest_directory(
    raw_dir: str | Path = CONFIG.raw_videos_dir,
    force: bool = False,
) -> int:
    """Ingest all video files in `raw_dir` into ChromaDB."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        logger.info(
            "No video files found in %s. Upload videos via the Web UI or place .mp4 files in %s.",
            raw_path,
            raw_path,
        )
        return 0

    encoder = ClipEncoder()
    store = ChromaStore()
    total_indexed = 0

    for video_path in videos:
        if not force and store.is_video_indexed(video_path.name):
            logger.info("Skipping %s (already indexed in ChromaDB)", video_path.name)
            continue

        if force:
            store.delete_video(video_path.name)

        duration = get_duration(video_path)
        segments = make_segments(duration, seg_len=CONFIG.segment_length)
        logger.info(
            "Ingesting %s (%.1fs -> %d segments)...",
            video_path.name,
            duration,
            len(segments),
        )

        frame_paths_per_seg: list[list[Path]] = []
        embeddings_per_seg = []

        for start, end in tqdm(segments, desc=f"Indexing {video_path.name}", unit="seg"):
            frames = extract_frames(
                video_path,
                start=start,
                end=end,
                fps=CONFIG.sample_fps,
            )
            frame_paths_per_seg.append(frames)
            if frames:
                embs = encoder.encode_images(frames)
            else:
                embs = encoder.encode_images([])
            embeddings_per_seg.append(embs)

        added = store.add_segments(
            video_name=video_path.name,
            segments=segments,
            frame_paths_per_segment=frame_paths_per_seg,
            frame_embeddings_per_segment=embeddings_per_seg,
        )
        total_indexed += added

    return total_indexed


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest videos from data/raw/ into ChromaDB.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=CONFIG.raw_videos_dir,
        help="Path to directory containing raw videos.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index videos even if they already exist in ChromaDB.",
    )
    args = parser.parse_args()
    total = ingest_directory(raw_dir=args.raw_dir, force=args.force)
    logger.info("Ingestion complete. Newly indexed segments: %d", total)


if __name__ == "__main__":
    main()
