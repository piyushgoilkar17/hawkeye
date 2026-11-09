"""Compare CLIP retrieval vs VLM reranking order side-by-side."""

from __future__ import annotations

import sys
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.search.reranker import VLMReranker
from hawkeye.search.retriever import Retriever, format_timestamp
from hawkeye.store.chroma_store import ChromaStore

DEFAULT_QUERIES = [
    "car overtaking on the road",
    "person walking at night",
    "emergency vehicle with flashing lights",
]


def main() -> None:
    queries = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_QUERIES

    encoder = ClipEncoder()
    store = ChromaStore()
    if store.mean_col.count() == 0:
        print("No videos indexed in ChromaDB yet. Upload/ingest a video first.")
        return

    retriever = Retriever(encoder=encoder, store=store)
    reranker = VLMReranker(encoder=encoder)

    for q in queries:
        clip_candidates = retriever.search_text(q, k=10, pooling="mean")
        if not clip_candidates:
            print(f"\nQuery: {q!r} -> No matching segments found.")
            continue
        reranked = reranker.rerank(q, clip_candidates, top_n=5)

        print(f"\nQuery: {q!r}")
        print(f"{'Rank':<5} | {'Stage 1 (CLIP)':<36} | {'Stage 2 (Reranked)':<36}")
        print("-" * 84)
        for i in range(min(5, len(clip_candidates))):
            c = clip_candidates[i]
            r = reranked[i]
            c_str = f"{c.video} {format_timestamp(c.start)}-{format_timestamp(c.end)} ({c.score:.2f})"
            r_str = (
                f"{r.video} {format_timestamp(r.start)}-{format_timestamp(r.end)} "
                f"(vlm={r.vlm_score:.0f}, clip={r.score:.2f})"
            )
            print(f"#{i + 1:<4} | {c_str:<36} | {r_str:<36}")


if __name__ == "__main__":
    main()
