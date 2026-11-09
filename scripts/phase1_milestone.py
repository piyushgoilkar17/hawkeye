"""Phase 1 Milestone script: inspect a user video, compute segments, and extract frames."""

from __future__ import annotations

import sys
from pathlib import Path

from hawkeye.ingest.frames import extract_frames
from hawkeye.ingest.segmenter import get_duration, make_segments


def main() -> None:
    if len(sys.argv) > 1:
        video_path = Path(sys.argv[1])
    else:
        raw_dir = Path("data/raw")
        videos = sorted(raw_dir.glob("*.mp4"))
        if not videos:
            print("Usage: python scripts/phase1_milestone.py <path_to_video.mp4>")
            print("Or place an .mp4 file in data/raw/ first.")
            return
        video_path = videos[0]

    duration = get_duration(video_path)
    segments = make_segments(duration, seg_len=5.0)

    print(f"{video_path.name}: {duration:.1f}s -> {len(segments)} segments")

    if segments:
        start, end = segments[0]
        frames = extract_frames(video_path, start=start, end=end, fps=1.0)
        print(f"segment 0: {int(start)}-{int(end)}s  -> {len(frames)} frames saved")


if __name__ == "__main__":
    main()
