"""Frame extraction utilities using ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def get_ffmpeg_bin() -> str:
    """Resolve the ffmpeg binary path."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    return "ffmpeg"


def extract_frames(
    video_path: str | Path,
    start: float,
    end: float,
    fps: float = 1.0,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Extract frames from a video between `start` and `end` seconds at `fps` rate.

    Places `-ss` before `-i` for fast keyframe-seeking, and uses `-t` for the
    segment duration. Saves extracted JPEG frames to `output_dir`.

    Args:
        video_path: Path to the source video file.
        start: Segment start time in seconds.
        end: Segment end time in seconds.
        fps: Frames per second to sample (default 1.0).
        output_dir: Directory where extracted frames will be written.
            Defaults to `data/frames/<video_stem>/seg_<start>_<end>/`.

    Returns:
        Sorted list of Paths to the extracted JPEG frame files.
    """
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    if end <= start:
        raise ValueError(f"end ({end}) must be greater than start ({start})")

    duration = end - start
    if output_dir is None:
        out_dir = (
            Path("data/frames")
            / vpath.stem
            / f"seg_{int(start):05d}_{int(end):05d}"
        )
    else:
        out_dir = Path(output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = out_dir / "frame_%02d.jpg"

    cmd = [
        get_ffmpeg_bin(),
        "-y",
        "-ss",
        str(start),
        "-i",
        str(vpath),
        "-t",
        str(duration),
        "-vf",
        f"fps={fps}",
        "-q:v",
        "2",
        "-loglevel",
        "error",
        str(output_pattern),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg frame extraction failed (exit {result.returncode}): {result.stderr.strip()}"
        )

    return sorted(out_dir.glob("frame_*.jpg"))
