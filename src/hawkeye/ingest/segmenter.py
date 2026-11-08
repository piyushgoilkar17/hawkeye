"""Video segmentation utilities using ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def get_ffprobe_bin() -> str:
    """Resolve the ffprobe binary path."""
    found = shutil.which("ffprobe")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"):
        if Path(candidate).exists():
            return candidate
    return "ffprobe"


def get_duration(video_path: str | Path) -> float:
    """Return the duration of a video in seconds using ffprobe.

    Args:
        video_path: Path to the input video file.

    Returns:
        Duration of the video in seconds as a float.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If ffprobe fails or cannot parse the duration.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        get_ffprobe_bin(),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed on {path} (exit {result.returncode}): {result.stderr.strip()}"
        )

    try:
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not parse duration from ffprobe output: {result.stdout}") from exc


def make_segments(duration: float, seg_len: float = 5.0) -> list[tuple[float, float]]:
    """Compute logical [start, end) timestamp segments for a video.

    Uses logical segmentation rather than physically splitting the video file,
    avoiding keyframe-snapping inaccuracies from `ffmpeg -c copy`.

    Args:
        duration: Total video duration in seconds.
        seg_len: Target length of each segment in seconds (default 5.0).

    Returns:
        List of (start, end) tuples in seconds.
    """
    if duration <= 0:
        return []
    if seg_len <= 0:
        raise ValueError("seg_len must be positive")

    segments: list[tuple[float, float]] = []
    start = 0.0
    while start < duration:
        end = min(round(start + seg_len, 3), round(duration, 3))
        if end > start:
            segments.append((round(start, 3), end))
        start = round(start + seg_len, 3)

    return segments
