"""Streamlit UI for HawkEye."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from PIL import Image
import streamlit as st

from hawkeye.clips.clipper import cut_clip
from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.ingest.frames import extract_frames
from hawkeye.ingest.segmenter import get_duration, make_segments
from hawkeye.search.reranker import VLMReranker
from hawkeye.search.retriever import Retriever, format_timestamp
from hawkeye.store.chroma_store import ChromaStore

PRESET_QUERIES = [
    "white truck overtaking on the highway",
    "red car stopped at red traffic light intersection",
    "person walking across crosswalk at night",
    "blue police car with flashing lights at night",
    "white ambulance with red cross on highway",
    "silver sedan driving in heavy rain",
    "orange construction cones blocking highway lane",
    "yellow school bus driving on city street",
]


@st.cache_resource
def load_pipeline() -> tuple[Retriever, VLMReranker]:
    encoder = ClipEncoder()
    store = ChromaStore()
    retriever = Retriever(encoder=encoder, store=store)
    reranker = VLMReranker(encoder=encoder)
    return retriever, reranker


def main() -> None:
    st.set_page_config(
        page_title="HawkEye - Video Forensics",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }
        div[data-testid="stMetricValue"] { font-size: 1.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("HawkEye: Video Forensics Search")
    st.caption(
        "Two-stage video retrieval (CLIP + ChromaDB) and VLM reranking with FFmpeg clip extraction."
    )

    retriever, reranker = load_pipeline()

    with st.sidebar:
        st.header("Search Settings")
        pooling = st.selectbox(
            "Pooling Strategy",
            options=["max_frame", "mean"],
            index=0,
        )
        top_k = st.slider(
            "Stage 1: Top-K Candidates",
            min_value=5,
            max_value=50,
            value=18,
            step=1,
        )
        use_reranker = st.checkbox("Stage 2: Enable VLM Reranking", value=True)
        top_n = st.slider("Clips to Display (Top-N)", min_value=1, max_value=12, value=6)
        pad_sec = st.slider(
            "Clip Padding (seconds)",
            min_value=1.0,
            max_value=6.0,
            value=4.0,
            step=0.5,
        )

        st.divider()
        st.subheader("Index Status")
        c1, c2 = st.columns(2)
        c1.metric("Segments", retriever.store.mean_col.count())
        c2.metric("Frames", retriever.store.frame_col.count())
        st.caption(f"Device: `{retriever.encoder.device.upper()}`")

        st.divider()
        st.subheader("Upload & Index MP4")
        uploaded_video = st.file_uploader("Add MP4 video", type=["mp4"])
        if uploaded_video is not None and st.button("Ingest Uploaded Video", use_container_width=True):
            dest = CONFIG.raw_videos_dir / Path(uploaded_video.name).name
            CONFIG.raw_videos_dir.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as f:
                shutil.copyfileobj(uploaded_video, f)
            with st.spinner(f"Indexing {dest.name}..."):
                dur = get_duration(dest)
                segs = make_segments(dur, seg_len=CONFIG.segment_length)
                fpaths_list, embs_list = [], []
                for s, e in segs:
                    frames = extract_frames(dest, start=s, end=e, fps=CONFIG.sample_fps)
                    fpaths_list.append(frames)
                    embs_list.append(retriever.encoder.encode_images(frames))
                added = retriever.store.add_segments(dest.name, segs, fpaths_list, embs_list)
            st.success(f"Indexed {dest.name} ({added} segments)")
            st.rerun()

    if "query_text" not in st.session_state:
        st.session_state.query_text = PRESET_QUERIES[0]

    st.markdown("**Sample Queries:**")
    preset_cols = st.columns(4)
    for i, pq in enumerate(PRESET_QUERIES):
        if preset_cols[i % 4].button(pq, key=f"preset_{i}", use_container_width=True):
            st.session_state.query_text = pq

    col_text, col_img = st.columns([2, 1])
    with col_text:
        query_text = st.text_input(
            "Incident Query",
            value=st.session_state.query_text,
            placeholder="Describe the incident...",
        )
    with col_img:
        uploaded_file = st.file_uploader(
            "Reference Image (optional)",
            type=["jpg", "jpeg", "png"],
        )

    t0 = time.perf_counter()
    if uploaded_file is not None:
        ref_img = Image.open(uploaded_file).convert("RGB")
        candidates = retriever.search_image(ref_img, k=top_k, pooling=pooling)
        effective_query = query_text.strip() or "uploaded reference image"
    elif query_text.strip():
        effective_query = query_text.strip()
        candidates = retriever.search_text(effective_query, k=top_k, pooling=pooling)
    else:
        st.warning("Enter a text query or upload a reference image.")
        return
    t_retrieve = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if use_reranker and candidates:
        results = reranker.rerank(effective_query, candidates, top_n=top_n)
    else:
        results = candidates[:top_n]
    t_rerank = (time.perf_counter() - t1) * 1000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matched Clips", f"{len(results)}")
    m2.metric("Stage 1 Retrieval", f"{t_retrieve:.1f} ms")
    m3.metric("Stage 2 Rerank", f"{t_rerank:.1f} ms")
    m4.metric("Pooling Mode", pooling)

    tab_clips, tab_compare = st.tabs(["Video Clips", "Stage 1 vs Stage 2 Comparison"])

    with tab_clips:
        cols = st.columns(2)
        for idx, rec in enumerate(results):
            with cols[idx % 2]:
                with st.container(border=True):
                    ts_range = f"{format_timestamp(rec.start)} - {format_timestamp(rec.end)}"
                    score_badge = f"**CLIP:** `{rec.score:.3f}`"
                    if rec.vlm_score is not None:
                        score_badge += f" | **VLM:** `{rec.vlm_score:.0f}/10`"
                    st.subheader(f"#{idx + 1} · `{rec.video}` ({ts_range})")
                    st.markdown(score_badge)

                    try:
                        clip_path = cut_clip(
                            rec.video,
                            rec.start,
                            rec.end,
                            pad=pad_sec,
                            reencode=True,
                        )
                        st.video(str(clip_path))
                    except Exception as exc:
                        st.error(f"Could not cut clip: {exc}")

                    existing_frames = [p for p in rec.frame_paths if Path(p).exists()]
                    if existing_frames:
                        with st.expander("View Sampled Segment Frames"):
                            fcols = st.columns(len(existing_frames[:5]))
                            for fcol, fpath in zip(fcols, existing_frames[:5]):
                                fcol.image(fpath, use_container_width=True)

    with tab_compare:
        rows = []
        for i in range(min(len(candidates), len(results))):
            c = candidates[i]
            r = results[i]
            rows.append(
                {
                    "Rank": f"#{i + 1}",
                    "Stage 1 (CLIP)": f"{c.video} ({format_timestamp(c.start)}-{format_timestamp(c.end)}) [cos={c.score:.3f}]",
                    "Stage 2 (Reranked)": (
                        f"{r.video} ({format_timestamp(r.start)}-{format_timestamp(r.end)}) "
                        f"[vlm={r.vlm_score or 0:.0f}/10, cos={r.score:.3f}]"
                    ),
                }
            )
        st.table(rows)


if __name__ == "__main__":
    main()
