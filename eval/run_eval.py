"""Phase 6 Evaluation Harness: Recall@k (k=1, 3, 10) and stage-by-stage latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hawkeye.clips.clipper import cut_clip
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.search.reranker import VLMReranker
from hawkeye.store.chroma_store import ChromaStore, SegmentRecord


def intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    """Return True if time interval `[a_start, a_end]` overlaps `[b_start, b_end]`."""
    return max(a_start, b_start) < min(a_end, b_end)


def is_hit(
    record: SegmentRecord,
    expected_video: str,
    relevant_ranges: list[list[float]],
) -> bool:
    """Check if a retrieved segment matches the ground-truth video and time range."""
    if record.video == expected_video:
        for r_start, r_end in relevant_ranges:
            if intervals_overlap(record.start, record.end, float(r_start), float(r_end)):
                return True
    return False


def evaluate(queries_path: str | Path = Path("eval/queries.json")) -> dict[str, Any]:
    """Run the evaluation suite against indexed videos and print markdown tables."""
    qpath = Path(queries_path)
    items = json.loads(qpath.read_text(encoding="utf-8"))

    encoder = ClipEncoder()
    store = ChromaStore()
    if store.mean_col.count() == 0:
        print("No videos are currently indexed in ChromaDB. Upload/ingest videos first.")
        return {}

    reranker = VLMReranker(encoder=encoder)
    _ = encoder.encode_text("warmup query")

    methods = ["clip_mean", "clip_max_frame", "clip_vlm_rerank"]
    hits: dict[str, dict[int, int]] = {m: {1: 0, 3: 0, 10: 0} for m in methods}

    embed_times_ms: list[float] = []
    chroma_times_ms: list[float] = []
    rerank_times_ms: list[float] = []
    clip_cut_times_ms: list[float] = []

    for item in items:
        query_text = item["query"]
        target_video = item["video"]
        rel_ranges = item["relevant"]

        t0 = time.perf_counter()
        q_vec = encoder.encode_text(query_text)
        embed_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        mean_results = store.query(q_vec, k=18, pooling="mean")
        chroma_times_ms.append((time.perf_counter() - t1) * 1000.0)

        max_results = store.query(q_vec, k=18, pooling="max_frame")

        t2 = time.perf_counter()
        reranked_results = reranker.rerank(query_text, max_results[:12], top_n=10)
        rerank_times_ms.append((time.perf_counter() - t2) * 1000.0)

        for k in (1, 3, 10):
            if any(is_hit(r, target_video, rel_ranges) for r in mean_results[:k]):
                hits["clip_mean"][k] += 1
            if any(is_hit(r, target_video, rel_ranges) for r in max_results[:k]):
                hits["clip_max_frame"][k] += 1
            if any(is_hit(r, target_video, rel_ranges) for r in reranked_results[:k]):
                hits["clip_vlm_rerank"][k] += 1

    sample_records = store.query(encoder.encode_text("vehicle"), k=5, pooling="mean")
    for idx, rec in enumerate(sample_records[:5]):
        try:
            t_cut = time.perf_counter()
            cut_clip(
                rec.video,
                rec.start,
                rec.end,
                output_dir=Path("data/clips/eval_bench") / f"run_{idx}",
                reencode=False,
            )
            clip_cut_times_ms.append((time.perf_counter() - t_cut) * 1000.0)
        except Exception:
            pass

    total_q = len(items)
    summary: dict[str, Any] = {
        "num_queries": total_q,
        "accuracy": {},
        "latency_ms": {},
    }

    for m in methods:
        summary["accuracy"][m] = {
            f"Top-{k}": round(100.0 * hits[m][k] / total_q, 1) for k in (1, 3, 10)
        }

    for stage_name, values in [
        ("Query Embedding (CLIP)", embed_times_ms),
        ("ChromaDB Vector Search", chroma_times_ms),
        ("Stage 2 Reranking (VLM)", rerank_times_ms),
        ("FFmpeg Clip Cutting (-c copy)", clip_cut_times_ms),
    ]:
        arr = np.array(values, dtype=np.float64) if values else np.array([0.0])
        summary["latency_ms"][stage_name] = {
            "median": round(float(np.median(arr)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
        }

    print("\n### Retrieval & Reranking Accuracy\n")
    print("| Method | Top-1 | Top-3 | Top-10 |")
    print("|---|---|---|---|")
    labels = {
        "clip_mean": "CLIP only (Mean Pooling)",
        "clip_max_frame": "CLIP only (Per-Frame Max)",
        "clip_vlm_rerank": "CLIP + VLM Rerank",
    }
    for m in methods:
        acc = summary["accuracy"][m]
        print(f"| {labels[m]} | {acc['Top-1']:.1f}% | {acc['Top-3']:.1f}% | {acc['Top-10']:.1f}% |")

    print("\n### Pipeline Stage Latency (ms)\n")
    print("| Stage | Median (ms) | p95 (ms) |")
    print("|---|---|---|")
    for stage_name, stats in summary["latency_ms"].items():
        print(f"| {stage_name} | {stats['median']:.2f} ms | {stats['p95']:.2f} ms |")

    return summary


if __name__ == "__main__":
    evaluate()
