"""ChromaDB vector store supporting mean-pooled and per-frame segment indexing (Phase 3)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import l2_normalize

logger = logging.getLogger(__name__)


@dataclass
class SegmentRecord:
    """Represents a video segment to be stored or retrieved from ChromaDB."""

    segment_id: str
    video: str
    start: float
    end: float
    frame_paths: list[str] = field(default_factory=list)
    score: float = 0.0
    vlm_score: float | None = None
    clip_url: str | None = None


class ChromaStore:
    """Manages ChromaDB collections for HawkEye video segments.

    Supports both indexing strategies required by Phase 3 & Phase 6:
      - `mean`: Mean-pools frame embeddings into one L2-normalized vector per segment.
      - `max_frame`: Stores individual frame vectors and aggregates by max similarity per segment.
    """

    def __init__(
        self,
        persist_dir: str | Path = CONFIG.chroma_dir,
        mean_collection_name: str = CONFIG.collection_mean,
        frame_collection_name: str = CONFIG.collection_frames,
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.mean_col = self.client.get_or_create_collection(
            name=mean_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.frame_col = self.client.get_or_create_collection(
            name=frame_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def is_video_indexed(self, video_name: str) -> bool:
        """Check whether a video has already been indexed in the mean collection."""
        res = self.mean_col.get(where={"video": video_name}, limit=1)
        return bool(res and res.get("ids"))

    def add_segments(
        self,
        video_name: str,
        segments: Sequence[tuple[float, float]],
        frame_paths_per_segment: Sequence[Sequence[str | Path]],
        frame_embeddings_per_segment: Sequence[np.ndarray],
    ) -> int:
        """Index a video's segments into both mean-pooled and per-frame collections.

        Args:
            video_name: Filename of the video (e.g., `video1.mp4`).
            segments: List of `(start, end)` timestamps in seconds.
            frame_paths_per_segment: Extracted frame file paths for each segment.
            frame_embeddings_per_segment: Array of shape `(num_frames, dim)` for each segment.

        Returns:
            Number of segments added.
        """
        mean_ids: list[str] = []
        mean_embeddings: list[list[float]] = []
        mean_metadatas: list[dict[str, Any]] = []

        frame_ids: list[str] = []
        frame_embeddings: list[list[float]] = []
        frame_metadatas: list[dict[str, Any]] = []

        video_stem = Path(video_name).stem

        for idx, ((start, end), fpaths, fembs) in enumerate(
            zip(segments, frame_paths_per_segment, frame_embeddings_per_segment)
        ):
            if fembs is None or len(fembs) == 0:
                continue

            seg_id = f"{video_stem}_{idx:04d}"
            str_paths = [str(p) for p in fpaths]
            frames_json = json.dumps(str_paths)

            # Option A: Mean pooling across frames in the segment, then L2-normalize
            mean_vec = l2_normalize(np.mean(fembs, axis=0))
            mean_ids.append(seg_id)
            mean_embeddings.append(mean_vec.tolist())
            mean_metadatas.append(
                {
                    "video": video_name,
                    "segment_id": seg_id,
                    "start": float(start),
                    "end": float(end),
                    "frame_paths": frames_json,
                }
            )

            # Option B: Per-frame storage
            for f_idx, f_vec in enumerate(fembs):
                norm_f = l2_normalize(f_vec)
                frame_ids.append(f"{seg_id}_f{f_idx:02d}")
                frame_embeddings.append(norm_f.tolist())
                frame_metadatas.append(
                    {
                        "video": video_name,
                        "segment_id": seg_id,
                        "start": float(start),
                        "end": float(end),
                        "frame_index": f_idx,
                        "frame_paths": frames_json,
                    }
                )

        if mean_ids:
            self.mean_col.upsert(
                ids=mean_ids,
                embeddings=mean_embeddings,
                metadatas=mean_metadatas,
            )
        if frame_ids:
            self.frame_col.upsert(
                ids=frame_ids,
                embeddings=frame_embeddings,
                metadatas=frame_metadatas,
            )

        logger.info(
            "Indexed %d segments (%d frames) for %s",
            len(mean_ids),
            len(frame_ids),
            video_name,
        )
        return len(mean_ids)

    def query(
        self,
        vector: np.ndarray | Sequence[float],
        k: int = CONFIG.retrieve_top_k,
        pooling: str = CONFIG.default_pooling,
    ) -> list[SegmentRecord]:
        """Query the vector store for the top-k matching segments.

        Args:
            vector: 1D query embedding vector (L2-normalized).
            k: Number of candidate segments to return.
            pooling: Either `"mean"` (Option A: mean-pooled segment vectors) or
                `"max_frame"` (Option B: per-frame vectors aggregated by max score).

        Returns:
            List of `SegmentRecord` sorted by descending cosine similarity score.
        """
        q_list = vector.tolist() if isinstance(vector, np.ndarray) else list(vector)

        if pooling == "mean":
            total = self.mean_col.count()
            if total == 0:
                return []
            res = self.mean_col.query(
                query_embeddings=[q_list],
                n_results=min(k, total),
                include=["metadatas", "distances"],
            )
            ids = res["ids"][0]
            metas = res["metadatas"][0]
            dists = res["distances"][0]

            records: list[SegmentRecord] = []
            for seg_id, meta, dist in zip(ids, metas, dists):
                # ChromaDB cosine distance is (1 - cosine_similarity)
                sim = float(1.0 - dist)
                records.append(
                    SegmentRecord(
                        segment_id=seg_id,
                        video=str(meta["video"]),
                        start=float(meta["start"]),
                        end=float(meta["end"]),
                        frame_paths=json.loads(meta.get("frame_paths", "[]")),
                        score=round(sim, 4),
                    )
                )
            records.sort(key=lambda r: r.score, reverse=True)
            return records[:k]

        if pooling == "max_frame":
            total = self.frame_col.count()
            if total == 0:
                return []
            # Fetch up to 5 * k frame matches so we can aggregate top-k distinct segments
            res = self.frame_col.query(
                query_embeddings=[q_list],
                n_results=min(k * 5, total),
                include=["metadatas", "distances"],
            )
            metas = res["metadatas"][0]
            dists = res["distances"][0]

            by_segment: dict[str, SegmentRecord] = {}
            for meta, dist in zip(metas, dists):
                seg_id = str(meta["segment_id"])
                sim = float(1.0 - dist)
                existing = by_segment.get(seg_id)
                if existing is None or sim > existing.score:
                    by_segment[seg_id] = SegmentRecord(
                        segment_id=seg_id,
                        video=str(meta["video"]),
                        start=float(meta["start"]),
                        end=float(meta["end"]),
                        frame_paths=json.loads(meta.get("frame_paths", "[]")),
                        score=round(sim, 4),
                    )

            ranked = sorted(by_segment.values(), key=lambda r: r.score, reverse=True)
            return ranked[:k]

        raise ValueError(f"Unknown pooling strategy '{pooling}'. Expected 'mean' or 'max_frame'.")

