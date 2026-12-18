"""FastAPI backend exposing `/search`, `/stats`, `/ingest-upload`, `/videos/{name}`, and the Web UI."""

from __future__ import annotations

import io
import logging
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from hawkeye.clips.clipper import cut_clip
from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.ingest.frames import extract_frames
from hawkeye.ingest.segmenter import get_duration, make_segments
from hawkeye.search.reranker import VLMReranker
from hawkeye.search.retriever import Retriever, format_timestamp
from hawkeye.store.chroma_store import ChromaStore

logger = logging.getLogger(__name__)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

_storage_hooks: list[Callable[[str], None]] = []


def register_storage_hook(hook: Callable[[str], None]) -> None:
    """Register a callback invoked after persistent `data/` mutations (e.g., volume commit)."""
    if hook not in _storage_hooks:
        _storage_hooks.append(hook)


def _notify_storage_change(reason: str) -> None:
    for hook in _storage_hooks:
        try:
            hook(reason)
        except Exception as exc:
            logger.warning("Storage hook failed (%s): %s", reason, exc)


app = FastAPI(
    title="HawkEye Video Forensics Platform",
    description="Upload CCTV or dashcam footage and search with natural language or reference images.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG.clips_dir.mkdir(parents=True, exist_ok=True)
CONFIG.frames_dir.mkdir(parents=True, exist_ok=True)
CONFIG.raw_videos_dir.mkdir(parents=True, exist_ok=True)

app.mount("/clips", StaticFiles(directory=str(CONFIG.clips_dir)), name="clips")
app.mount("/frames", StaticFiles(directory=str(CONFIG.frames_dir)), name="frames")
app.mount("/raw", StaticFiles(directory=str(CONFIG.raw_videos_dir)), name="raw")

_static_dir = Path("app/static")
if not _static_dir.exists():
    _static_dir = Path(__file__).resolve().parents[2] / "app" / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

_encoder: ClipEncoder | None = None
_store: ChromaStore | None = None
_retriever: Retriever | None = None
_reranker: VLMReranker | None = None


def _get_pipeline() -> tuple[Retriever, VLMReranker]:
    global _encoder, _store, _retriever, _reranker
    if _encoder is None:
        _encoder = ClipEncoder()
    if _store is None:
        _store = ChromaStore()
    if _retriever is None:
        _retriever = Retriever(encoder=_encoder, store=_store)
    if _reranker is None:
        _reranker = VLMReranker(encoder=_encoder)
    return _retriever, _reranker


class SearchResultItem(BaseModel):
    """Single matched video clip returned by `/search`."""

    rank: int
    segment_id: str
    video: str
    start: float
    end: float
    time_range: str
    score: float
    vlm_score: Optional[float] = None
    clip_url: Optional[str] = None
    frame_urls: list[str] = []


class SearchResponse(BaseModel):
    """Response schema for `/search`."""

    query: str
    pooling: str
    reranked: bool
    retrieve_ms: float
    rerank_ms: float
    total_ms: float
    results: list[SearchResultItem]


def _frame_path_to_url(frame_path: str) -> str:
    """Convert a local `data/frames/...` path into a `/frames/...` URL."""
    p = Path(frame_path)
    try:
        rel = p.relative_to(CONFIG.frames_dir)
        return f"/frames/{rel.as_posix()}"
    except ValueError:
        parts = p.parts
        if "frames" in parts:
            idx = parts.index("frames")
            return "/frames/" + "/".join(parts[idx + 1 :])
        return f"/frames/{p.name}"


def _list_raw_videos() -> list[dict[str, object]]:
    """Return metadata for user-uploaded videos in `data/raw/`."""
    videos = []
    for p in sorted(CONFIG.raw_videos_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
            size_mb = round(p.stat().st_size / (1024 * 1024), 2)
            try:
                dur = round(get_duration(p), 1)
            except Exception:
                dur = 0.0
            videos.append({"name": p.name, "size_mb": size_mb, "duration_sec": dur})
    return videos


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the HawkEye Web UI."""
    ui_path = Path("app/static/index.html")
    if not ui_path.exists():
        ui_path = Path(__file__).resolve().parents[2] / "app" / "static" / "index.html"
    if ui_path.exists():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>HawkEye API is running. UI file not found.</h1>")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, object]:
    """Return index statistics and uploaded videos."""
    retriever, _ = _get_pipeline()
    video_items = _list_raw_videos()
    return {
        "segments_indexed": retriever.store.mean_col.count(),
        "frames_indexed": retriever.store.frame_col.count(),
        "videos": [v["name"] for v in video_items],
        "video_details": video_items,
        "device": retriever.encoder.device,
        "clip_model": retriever.encoder.model_name,
    }


@app.post("/ingest-upload")
async def ingest_uploaded_video(video: UploadFile = File(...)) -> dict[str, object]:
    """Upload a user video file, segment it into 5s intervals, extract frames, and index into ChromaDB."""
    if not video.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = Path(video.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{suffix}'. Upload MP4, MOV, MKV, WEBM, or AVI.",
        )

    dest_path = CONFIG.raw_videos_dir / safe_name
    with dest_path.open("wb") as out_file:
        shutil.copyfileobj(video.file, out_file)

    retriever, _ = _get_pipeline()
    # Remove any previous index entries for the same filename before re-indexing
    retriever.store.delete_video(safe_name)

    duration = get_duration(dest_path)
    segments = make_segments(duration, seg_len=CONFIG.segment_length)

    frame_paths_per_seg = []
    embeddings_per_seg = []
    for start, end in segments:
        frames = extract_frames(dest_path, start=start, end=end, fps=CONFIG.sample_fps)
        frame_paths_per_seg.append(frames)
        embs = (
            retriever.encoder.encode_images(frames)
            if frames
            else retriever.encoder.encode_images([])
        )
        embeddings_per_seg.append(embs)

    added = retriever.store.add_segments(
        video_name=safe_name,
        segments=segments,
        frame_paths_per_segment=frame_paths_per_seg,
        frame_embeddings_per_segment=embeddings_per_seg,
    )
    _notify_storage_change(f"ingest:{safe_name}")
    return {
        "video": safe_name,
        "duration_sec": round(duration, 2),
        "segments_added": added,
        "total_segments": retriever.store.mean_col.count(),
    }


@app.delete("/videos/{video_name}")
def delete_video(video_name: str) -> dict[str, object]:
    """Delete an uploaded video and its indexed segments, frames, and clips."""
    safe_name = Path(video_name).name
    retriever, _ = _get_pipeline()
    retriever.store.delete_video(safe_name)

    raw_path = CONFIG.raw_videos_dir / safe_name
    if raw_path.exists():
        raw_path.unlink()

    stem = Path(safe_name).stem
    frames_subdir = CONFIG.frames_dir / stem
    if frames_subdir.exists():
        shutil.rmtree(frames_subdir, ignore_errors=True)

    for clip_file in CONFIG.clips_dir.glob(f"{stem}_*.mp4"):
        clip_file.unlink(missing_ok=True)

    _notify_storage_change(f"delete:{safe_name}")
    return {
        "deleted": safe_name,
        "total_segments": retriever.store.mean_col.count(),
    }


@app.post("/search", response_model=SearchResponse)
async def search(
    query: Optional[str] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
    video_filter: Optional[str] = Form(default=None),
    top_k: int = Form(default=CONFIG.retrieve_top_k),
    top_n: int = Form(default=CONFIG.rerank_top_n),
    pooling: str = Form(default=CONFIG.default_pooling),
    use_reranker: bool = Form(default=True),
    generate_clips: bool = Form(default=True),
    pad: float = Form(default=CONFIG.clip_padding_sec),
) -> SearchResponse:
    """Search indexed video segments by text query or uploaded reference image."""
    if (not query or not query.strip()) and image is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either a non-empty `query` string or an uploaded `image`.",
        )

    t_start = time.perf_counter()
    retriever, reranker = _get_pipeline()
    v_filter = video_filter.strip() if (video_filter and video_filter.strip()) else None

    t0 = time.perf_counter()
    if image is not None:
        raw_bytes = await image.read()
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        candidates = retriever.search_image(
            pil_img, k=top_k, pooling=pooling, video_filter=v_filter
        )
        effective_query = query.strip() if (query and query.strip()) else "matching visual scene"
    else:
        effective_query = query.strip()  # type: ignore[union-attr]
        candidates = retriever.search_text(
            effective_query, k=top_k, pooling=pooling, video_filter=v_filter
        )
    retrieve_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if use_reranker and candidates:
        final_records = reranker.rerank(effective_query, candidates, top_n=top_n)
    else:
        final_records = candidates[:top_n]
    rerank_ms = (time.perf_counter() - t1) * 1000.0

    items: list[SearchResultItem] = []
    for idx, rec in enumerate(final_records):
        clip_url: str | None = None
        if generate_clips:
            try:
                clip_path = cut_clip(rec.video, rec.start, rec.end, pad=pad, reencode=True)
                clip_url = f"/clips/{clip_path.name}"
            except Exception as exc:
                logger.warning("Could not cut clip for %s: %s", rec.segment_id, exc)

        frame_urls = [_frame_path_to_url(fp) for fp in rec.frame_paths]
        items.append(
            SearchResultItem(
                rank=idx + 1,
                segment_id=rec.segment_id,
                video=rec.video,
                start=rec.start,
                end=rec.end,
                time_range=f"{format_timestamp(rec.start)} - {format_timestamp(rec.end)}",
                score=rec.score,
                vlm_score=rec.vlm_score,
                clip_url=clip_url,
                frame_urls=frame_urls,
            )
        )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return SearchResponse(
        query=effective_query,
        pooling=pooling,
        reranked=use_reranker,
        retrieve_ms=round(retrieve_ms, 2),
        rerank_ms=round(rerank_ms, 2),
        total_ms=round(total_ms, 2),
        results=items,
    )
