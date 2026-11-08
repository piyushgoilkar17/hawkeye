"""Phase 1 Milestone script: inspect a video, compute segments, and extract frames."""

from __future__ import annotations

import sys
from pathlib import Path

from hawkeye.ingest.frames import extract_frames
from hawkeye.ingest.segmenter import get_duration, make_segments


def main() -> None:
    raw_dir = Path("data/raw")
    videos = sorted(raw_dir.glob("*.mp4"))
    if not videos:
        print("No .mp4 videos found in data/raw/. Generating a synthetic test video with ffmpeg...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        sample_video = raw_dir / "video1.mp4"
        import subprocess

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=15.4:size=640x360:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-loglevel",
                "error",
                str(sample_video),
            ],
            check=True,
        )
        videos = [sample_video]

    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else videos[0]
    duration = get_duration(video_path)
    segments = make_segments(duration, seg_len=5.0)

    print(f"{video_path.name}: {duration:.1f}s -> {len(segments)} segments")

    if segments:
        start, end = segments[0]
        frames = extract_frames(video_path, start=start, end=end, fps=1.0)
        print(f"segment 0: {int(start)}-{int(end)}s  -> {len(frames)} frames saved")


if __name__ == "__main__":
    main()

