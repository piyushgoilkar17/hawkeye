"""Phase 4 Milestone script: print CLIP order vs VLM Reranked order side-by-side for 5 queries."""

from __future__ import annotations

from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.search.reranker import VLMReranker
from hawkeye.search.retriever import Retriever, format_timestamp
from hawkeye.store.chroma_store import ChromaStore

SAMPLE_QUERIES = [
    "white truck overtaking on the highway",
    "red car stopped at red traffic light intersection",
    "person walking across crosswalk at night",
    "blue police car with flashing lights at night",
    "white ambulance with red cross on highway",
]


def main() -> None:
    encoder = ClipEncoder()
    store = ChromaStore()
    retriever = Retriever(encoder=encoder, store=store)
    reranker = VLMReranker(encoder=encoder)

    for q in SAMPLE_QUERIES:
        clip_candidates = retriever.search_text(q, k=10, pooling="mean")
        reranked = reranker.rerank(q, clip_candidates, top_n=5)

        print(f"\nQuery: {q!r}")
        print(f"{'Rank':<5} | {'CLIP-Only (Stage 1)':<38} | {'CLIP + VLM Rerank (Stage 2)':<38}")
        print("-" * 88)
        for i in range(min(5, len(clip_candidates))):
            c = clip_candidates[i]
            r = reranked[i]
            c_str = f"{c.video} {format_timestamp(c.start)}-{format_timestamp(c.end)} ({c.score:.2f})"
            r_str = (
                f"{r.video} {format_timestamp(r.start)}-{format_timestamp(r.end)} "
                f"(vlm={r.vlm_score:.0f}, clip={r.score:.2f})"
            )
            print(f"#{i + 1:<4} | {c_str:<38} | {r_str:<38}")


if __name__ == "__main__":
    main()

