"""Unit tests for HawkEye across Phases 1-7."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hawkeye.clips.clipper import compute_clip_bounds
from hawkeye.embed.clip_encoder import l2_normalize
from hawkeye.ingest.segmenter import make_segments
from hawkeye.search.reranker import parse_vlm_score
from hawkeye.search.retriever import format_timestamp
from hawkeye.store.chroma_store import ChromaStore


def test_make_segments_boundary_math() -> None:
    assert make_segments(15.0, seg_len=5.0) == [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0)]
    partial = make_segments(1823.4, seg_len=5.0)
    assert len(partial) == 365
    assert partial[0] == (0.0, 5.0)
    assert partial[-1] == (1820.0, 1823.4)
    assert make_segments(0.0) == []
    with pytest.raises(ValueError):
        make_segments(10.0, seg_len=-1.0)


def test_clip_padding_edge_cases() -> None:
    # Start near 0: clamps to 0.0
    assert compute_clip_bounds(start=2.0, end=7.0, video_duration=30.0, pad=4.0) == (0.0, 11.0)
    # End near video duration: clamps to duration
    assert compute_clip_bounds(start=25.0, end=30.0, video_duration=30.0, pad=4.0) == (21.0, 30.0)
    # Normal interior segment: adds pad to both ends (5s -> 13s)
    assert compute_clip_bounds(start=10.0, end=15.0, video_duration=30.0, pad=4.0) == (6.0, 19.0)
    with pytest.raises(ValueError):
        compute_clip_bounds(start=15.0, end=10.0, video_duration=30.0, pad=4.0)


def test_parse_vlm_score() -> None:
    assert parse_vlm_score("8") == 8.0
    assert parse_vlm_score("I'd say 7 because the white truck is overtaking.") == 7.0
    assert parse_vlm_score("Score: 10/10") == 10.0
    assert parse_vlm_score("0 - no truck visible") == 0.0
    assert parse_vlm_score("No integer here!", fallback=4.5) == 4.5
    assert parse_vlm_score("", fallback=5.0) == 5.0


def test_l2_normalize() -> None:
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    assert np.allclose(normed[0], [0.6, 0.8], atol=1e-5)
    assert np.allclose(normed[1], [0.0, 0.0], atol=1e-5)


def test_format_timestamp() -> None:
    assert format_timestamp(0.0) == "00:00:00"
    assert format_timestamp(755.0) == "00:12:35"
    assert format_timestamp(3661.2) == "01:01:01"


def test_chroma_store_tiny_fake_index(tmp_path: Path) -> None:
    store = ChromaStore(
        persist_dir=tmp_path / "test_chroma",
        mean_collection_name="test_mean",
        frame_collection_name="test_frames",
    )
    assert not store.is_video_indexed("fake_video.mp4")

    segments = [(0.0, 5.0), (5.0, 10.0)]
    frame_paths = [["f0_0.jpg", "f0_1.jpg"], ["f1_0.jpg", "f1_1.jpg"]]

    # Segment 0 points along axis 0; Segment 1 points along axis 1
    seg0_embs = np.array([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]], dtype=np.float32)
    seg1_embs = np.array([[0.0, 1.0, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]], dtype=np.float32)

    added = store.add_segments(
        video_name="fake_video.mp4",
        segments=segments,
        frame_paths_per_segment=frame_paths,
        frame_embeddings_per_segment=[seg0_embs, seg1_embs],
    )
    assert added == 2
    assert store.is_video_indexed("fake_video.mp4")

    # Query near axis 1 should rank segment 1 first in both mean and max_frame modes
    query_vec = l2_normalize(np.array([0.05, 0.95, 0.0, 0.0], dtype=np.float32))
    res_mean = store.query(query_vec, k=2, pooling="mean")
    assert len(res_mean) == 2
    assert res_mean[0].start == 5.0
    assert res_mean[0].score > res_mean[1].score

    res_max = store.query(query_vec, k=2, pooling="max_frame")
    assert len(res_max) == 2
    assert res_max[0].start == 5.0
    assert res_max[0].score > res_max[1].score


def test_fastapi_health_and_validation() -> None:
    from fastapi.testclient import TestClient
    from hawkeye.api import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    # Root should serve the HawkEye HTML dashboard
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "<title>HawkEye</title>" in root_resp.text

    # Static marquee images should be served
    for name in ("highway.jpg", "parking.jpg", "crosswalk.jpg", "loading_bay.jpg"):
        img_resp = client.get(f"/static/marquee/{name}")
        assert img_resp.status_code == 200

    # Missing both query and image should return 400
    bad_resp = client.post("/search", data={})
    assert bad_resp.status_code == 400


def test_storage_hook_registration() -> None:
    from hawkeye import api

    events: list[str] = []

    def hook(reason: str) -> None:
        events.append(reason)

    api.register_storage_hook(hook)
    api.register_storage_hook(hook)  # idempotent
    try:
        api._notify_storage_change("ingest:sample.mp4")
        assert events == ["ingest:sample.mp4"]
    finally:
        if hook in api._storage_hooks:
            api._storage_hooks.remove(hook)


def test_modal_app_compiles() -> None:
    import py_compile

    modal_path = Path(__file__).resolve().parents[1] / "modal_app.py"
    py_compile.compile(str(modal_path), doraise=True)


