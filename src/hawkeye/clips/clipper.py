"""Clip cutting utility with FFmpeg (Phase 5)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from hawkeye.config import CONFIG
from hawkeye.ingest.frames import get_ffmpeg_bin
from hawkeye.ingest.segmenter import get_duration

logger = logging.getLogger(__name__)


def _format_filename_time(seconds: float) -> str:
    """Format seconds as `HH-MM-SS` for clip filenames."""
    total_sec = max(0, int(round(seconds)))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}-{mins:02d}-{secs:02d}"


def compute_clip_bounds(
    start: float,
    end: float,
    video_duration: float,
    pad: float = CONFIG.clip_padding_sec,
) -> tuple[float, float]:
    """Compute padded `(clip_start, clip_end)` clamped to `[0.0, video_duration]`.

    Args:
        start: Matched segment start in seconds.
        end: Matched segment end in seconds.
        video_duration: Total video duration in seconds.
        pad: Padding in seconds to add before `start` and after `end` (default 4.0s,
            turning a 5s segment into a 13s clip).

    Returns:
        Tuple `(clip_start, clip_end)` clamped to valid video bounds.
    """
    if end < start:
        raise ValueError(f"end ({end}) must be >= start ({start})")
    if pad < 0:
        raise ValueError("pad must be non-negative")

    clip_start = max(0.0, round(start - pad, 3))
    clip_end = min(round(video_duration, 3), round(end + pad, 3))
    if clip_end <= clip_start:
        clip_end = min(round(video_duration, 3), round(clip_start + 1.0, 3))
    return clip_start, clip_end


def cut_clip(
    video: str | Path,
    start: float,
    end: float,
    pad: float = CONFIG.clip_padding_sec,
    output_dir: str | Path = CONFIG.clips_dir,
    reencode: bool = CONFIG.clip_reencode,
) -> Path:
    """Cut a playable `.mp4` clip around `[start, end]` with `pad` seconds on each side.

    Handles edge cases where `start - pad < 0` or `end + pad > video_duration`.
    Saves to `data/clips/<video_stem>_HH-MM-SS_HH-MM-SS.mp4`.

    Args:
        video: Path to the source video (or filename inside `data/raw/`).
        start: Segment start time in seconds.
        end: Segment end time in seconds.
        pad: Seconds of padding before and after the segment (default 4.0).
        output_dir: Directory to store generated clips.
        reencode: If True, re-encodes with `libx264` for frame-exact cuts and
            universal browser playback; if False, uses `-c copy` for instant cuts.

    Returns:
        Path to the generated `.mp4` clip file.
    """
    vpath = Path(video)
    if not vpath.exists():
        candidate = CONFIG.raw_videos_dir / vpath.name
        if candidate.exists():
            vpath = candidate
        else:
            raise FileNotFoundError(f"Source video not found: {video}")

    video_duration = get_duration(vpath)
    clip_start, clip_end = compute_clip_bounds(start, end, video_duration, pad=pad)
    clip_duration = round(clip_end - clip_start, 3)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_tag = _format_filename_time(clip_start)
    end_tag = _format_filename_time(clip_end)
    clip_path = out_dir / f"{vpath.stem}_{start_tag}_{end_tag}.mp4"

    if clip_path.exists() and clip_path.stat().st_size > 0:
        return clip_path

    if reencode:
        codec_args = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    else:
        codec_args = ["-c", "copy"]

    cmd = [
        get_ffmpeg_bin(),
        "-y",
        "-ss",
        str(clip_start),
        "-i",
        str(vpath),
        "-t",
        str(clip_duration),
        *codec_args,
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(clip_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg clip cutting failed (exit {result.returncode}): {result.stderr.strip()}"
        )

    return clip_path

