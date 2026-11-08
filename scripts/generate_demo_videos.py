"""Generate realistic multi-scene dashcam/surveillance test videos for HawkEye.

Renders visually distinct traffic/surveillance scenes using Pillow (sky, road, lane
markings, vehicles, pedestrians, lighting conditions, and scene banners) and encodes
them into H.264 `.mp4` videos in `data/raw/` using FFmpeg.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from hawkeye.config import CONFIG
from hawkeye.ingest.frames import get_ffmpeg_bin


def _draw_scene(
    scene_type: str,
    frame_idx: int,
    width: int = 640,
    height: int = 360,
) -> Image.Image:
    """Render a synthetic traffic/CCTV frame with recognizable visual features and text cues."""
    img = Image.new("RGB", (width, height), (135, 206, 235))
    draw = ImageDraw.Draw(img)

    # Background lighting & sky
    if "night" in scene_type:
        draw.rectangle([0, 0, width, height // 2], fill=(12, 16, 36))
        draw.rectangle([0, height // 2, width, height], fill=(35, 35, 42))
        # Streetlights & stars
        for sx in (80, 260, 440, 580):
            draw.ellipse([sx - 12, 40, sx + 12, 64], fill=(255, 240, 150))
            draw.line([sx, 64, sx, height // 2], fill=(110, 110, 120), width=3)
    elif "rain" in scene_type:
        draw.rectangle([0, 0, width, height // 2], fill=(95, 110, 125))
        draw.rectangle([0, height // 2, width, height], fill=(55, 60, 68))
        for rx in range(20, width, 35):
            ry = (rx * 7 + frame_idx * 25) % (height - 40)
            draw.line([rx, ry, rx - 8, ry + 22], fill=(185, 205, 230), width=2)
    elif "park" in scene_type or "grass" in scene_type:
        draw.rectangle([0, 0, width, height // 2], fill=(130, 200, 245))
        draw.rectangle([0, height // 2, width, height], fill=(60, 145, 65))
        draw.rectangle([0, height // 2 + 45, width, height - 30], fill=(80, 82, 88))
    else:
        # Daytime highway / city road
        draw.rectangle([0, 0, width, height // 2], fill=(125, 195, 245))
        draw.rectangle([0, height // 2, width, height], fill=(65, 68, 72))

    # Dashed lane dividers on the road
    road_mid = int(height * 0.72)
    for lx in range(0, width, 70):
        offset = (lx - frame_idx * 12) % width
        draw.rectangle([offset, road_mid - 3, offset + 35, road_mid + 3], fill=(245, 245, 245))

    shift = frame_idx * 18

    if scene_type == "white_truck_overtaking":
        # Slower blue car in right lane
        draw.rectangle([340, 245, 430, 285], fill=(40, 90, 200), outline=(10, 20, 60), width=2)
        # Large white semi-truck overtaking in upper lane
        tx = 90 + shift * 2
        draw.rectangle([tx, 185, tx + 165, 248], fill=(250, 250, 252), outline=(60, 60, 60), width=3)
        draw.rectangle([tx + 165, 202, tx + 210, 248], fill=(235, 235, 240), outline=(60, 60, 60), width=3)
        draw.ellipse([tx + 25, 238, tx + 55, 268], fill=(20, 20, 20))
        draw.ellipse([tx + 125, 238, tx + 155, 268], fill=(20, 20, 20))
        draw.ellipse([tx + 175, 238, tx + 205, 268], fill=(20, 20, 20))
        label = "WHITE TRUCK OVERTAKING ON THE HIGHWAY"

    elif scene_type == "red_car_intersection":
        # Traffic light pole
        draw.rectangle([520, 70, 548, 165], fill=(30, 30, 30))
        draw.ellipse([524, 76, 544, 96], fill=(255, 20, 20))
        draw.ellipse([524, 106, 544, 126], fill=(60, 60, 20))
        # Red sports car stopped at stop line
        draw.rectangle([495, height // 2, 505, height], fill=(255, 255, 255))
        cx = 280
        draw.rectangle([cx, 225, cx + 155, 275], fill=(225, 25, 30), outline=(90, 0, 0), width=3)
        draw.polygon([(cx + 30, 225), (cx + 60, 195), (cx + 120, 195), (cx + 140, 225)], fill=(200, 20, 25))
        draw.ellipse([cx + 20, 262, cx + 52, 294], fill=(20, 20, 20))
        draw.ellipse([cx + 108, 262, cx + 140, 294], fill=(20, 20, 20))
        label = "RED CAR STOPPED AT RED TRAFFIC LIGHT INTERSECTION"

    elif scene_type == "person_walking_night":
        # Zebra crosswalk
        for cy in range(height // 2 + 15, height - 15, 22):
            draw.rectangle([265, cy, 365, cy + 12], fill=(235, 235, 235))
        # Pedestrian walking across at night
        px = 290 + frame_idx * 8
        py = 195
        draw.ellipse([px - 14, py - 35, px + 14, py - 7], fill=(255, 220, 185))
        draw.rectangle([px - 12, py - 7, px + 12, py + 45], fill=(240, 240, 255))
        draw.line([px - 6, py + 45, px - 18, py + 85], fill=(200, 200, 220), width=6)
        draw.line([px + 6, py + 45, px + 18, py + 85], fill=(200, 200, 220), width=6)
        label = "PERSON WALKING ACROSS CROSSWALK AT NIGHT"

    elif scene_type == "yellow_school_bus":
        bx = 120 + shift
        draw.rectangle([bx, 175, bx + 230, 255], fill=(255, 205, 0), outline=(40, 30, 0), width=3)
        for wx in range(bx + 15, bx + 205, 32):
            draw.rectangle([wx, 188, wx + 22, 212], fill=(170, 220, 250), outline=(20, 20, 20))
        draw.ellipse([bx + 30, 242, bx + 66, 278], fill=(25, 25, 25))
        draw.ellipse([bx + 165, 242, bx + 201, 278], fill=(25, 25, 25))
        label = "YELLOW SCHOOL BUS DRIVING ON CITY STREET"

    elif scene_type == "blue_police_car_night":
        px = 160 + shift
        draw.rectangle([px, 220, px + 160, 272], fill=(20, 60, 195), outline=(255, 255, 255), width=2)
        draw.rectangle([px + 55, 220, px + 105, 272], fill=(245, 245, 250))
        # Flashing red & blue siren bar on roof
        draw.rectangle([px + 55, 198, px + 80, 215], fill=(255, 10, 20))
        draw.rectangle([px + 80, 198, px + 105, 215], fill=(20, 120, 255))
        draw.ellipse([px + 20, 258, px + 52, 290], fill=(20, 20, 20))
        draw.ellipse([px + 112, 258, px + 144, 290], fill=(20, 20, 20))
        label = "BLUE POLICE CAR WITH FLASHING LIGHTS AT NIGHT"

    elif scene_type == "green_delivery_van_park":
        vx = 180 + shift
        draw.rectangle([vx, 195, vx + 190, 265], fill=(25, 165, 65), outline=(10, 70, 25), width=3)
        draw.ellipse([vx + 25, 252, vx + 58, 285], fill=(25, 25, 25))
        draw.ellipse([vx + 135, 252, vx + 168, 285], fill=(25, 25, 25))
        label = "GREEN DELIVERY VAN NEAR GREEN PARK"

    elif scene_type == "silver_car_rain":
        sx = 150 + shift
        draw.rectangle([sx, 225, sx + 150, 272], fill=(192, 198, 205), outline=(90, 95, 100), width=2)
        draw.ellipse([sx + 20, 258, sx + 50, 288], fill=(25, 25, 25))
        draw.ellipse([sx + 105, 258, sx + 135, 288], fill=(25, 25, 25))
        label = "SILVER SEDAN DRIVING IN HEAVY RAIN"

    elif scene_type == "orange_construction_cones":
        for cx in (180, 260, 340, 420, 500):
            draw.polygon([(cx, 210), (cx - 18, 268), (cx + 18, 268)], fill=(255, 110, 0))
            draw.rectangle([cx - 22, 265, cx + 22, 273], fill=(240, 240, 240))
        label = "ORANGE CONSTRUCTION CONES BLOCKING HIGHWAY LANE"

    elif scene_type == "ambulance_emergency":
        ax = 135 + shift
        draw.rectangle([ax, 185, ax + 200, 262], fill=(250, 250, 250), outline=(200, 20, 20), width=3)
        # Red medical cross
        draw.rectangle([ax + 75, 200, ax + 95, 245], fill=(220, 15, 20))
        draw.rectangle([ax + 62, 213, ax + 108, 232], fill=(220, 15, 20))
        draw.rectangle([ax + 80, 170, ax + 115, 185], fill=(255, 20, 20))
        draw.ellipse([ax + 25, 250, ax + 58, 283], fill=(20, 20, 20))
        draw.ellipse([ax + 145, 250, ax + 178, 283], fill=(20, 20, 20))
        label = "WHITE AMBULANCE WITH RED CROSS ON HIGHWAY"

    else:
        # Empty highway road
        label = "EMPTY HIGHWAY ROAD IN DAYLIGHT"

    # Prominent visual caption bar at top for clear OCR/CLIP alignment as well as visual shapes
    draw.rectangle([0, 0, width, 36], fill=(15, 15, 20))
    draw.text((14, 10), label, fill=(255, 255, 255))
    return img


VIDEO_SCENES: dict[str, list[str]] = {
    "video1.mp4": [
        "empty_highway",            # 0 - 5s
        "red_car_intersection",     # 5 - 10s
        "white_truck_overtaking",   # 10 - 15s
        "empty_highway",            # 15 - 20s
        "person_walking_night",     # 20 - 25s
        "yellow_school_bus",        # 25 - 30s
    ],
    "video2.mp4": [
        "silver_car_rain",          # 0 - 5s
        "blue_police_car_night",    # 5 - 10s
        "empty_highway",            # 10 - 15s
        "green_delivery_van_park",  # 15 - 20s
        "orange_construction_cones",# 20 - 25s
        "ambulance_emergency",      # 25 - 30s
    ],
    "video3.mp4": [
        "yellow_school_bus",        # 0 - 5s
        "empty_highway",            # 5 - 10s
        "person_walking_night",     # 10 - 15s
        "white_truck_overtaking",   # 15 - 20s
        "red_car_intersection",     # 20 - 25s
        "blue_police_car_night",    # 25 - 30s
    ],
}


def generate_videos(output_dir: str | Path = CONFIG.raw_videos_dir, fps: int = 5) -> list[Path]:
    """Generate the 3 multi-scene 30-second `.mp4` videos in `data/raw/`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for video_name, scenes in VIDEO_SCENES.items():
        video_path = out_dir / video_name
        if video_path.exists() and video_path.stat().st_size > 0:
            generated.append(video_path)
            continue

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            frame_counter = 0
            for scene in scenes:
                # 5 seconds per scene at `fps` frames/sec
                for sub_idx in range(5 * fps):
                    img = _draw_scene(scene, sub_idx)
                    img.save(tmp_path / f"frame_{frame_counter:04d}.jpg", quality=92)
                    frame_counter += 1

            cmd = [
                get_ffmpeg_bin(),
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_path / "frame_%04d.jpg"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(fps),  # Keyframe every 1 second for clean seeking
                "-movflags",
                "+faststart",
                "-loglevel",
                "error",
                str(video_path),
            ]
            subprocess.run(cmd, check=True)
            generated.append(video_path)

    return generated


if __name__ == "__main__":
    paths = generate_videos()
    for p in paths:
        print(f"Ready: {p}")

