import cv2
import csv
import re
import argparse
import subprocess
import imageio_ffmpeg
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

ROOT = Path("clips/h264")
INPUT = ROOT / "predicted"
OUTPUT = ROOT / "predicted_roi"
MASKS = ROOT / "roi"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open("clips/clip_selection.csv") as f:
    scenes = {
        row["clip_id"]: row["scene"]
        for row in csv.DictReader(f)
    }

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

videos = sorted(INPUT.glob("*.mp4"))

if args.limit:
    videos = videos[:args.limit]

for video in videos:

    clip_id = re.search(r"clip_\d+", video.name).group()
    scene = scenes[clip_id]

    mask_path = MASKS / f"{scene}.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(mask_path)

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    mask_h, mask_w = mask.shape

    if abs((width / height) / (mask_w / mask_h) - 1) > 0.01:
        raise ValueError(f"ROI aspect ratio mismatch: {video}")

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    _, binary_mask = cv2.threshold(
        mask, 127, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    destination = OUTPUT / video.name

    command = [
        ffmpeg, "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pixel_format", "bgr24",
        "-video_size", f"{width}x{height}",
        "-framerate", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination)
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE
    )

    count = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            thickness = max(2, round(width / 600))

            # Dark outline for contrast
            cv2.drawContours(
                frame, contours, -1,
                (0, 0, 0), thickness + 2
            )

            # Yellow ROI boundary
            cv2.drawContours(
                frame, contours, -1,
                (0, 255, 255), thickness
            )

            process.stdin.write(frame.tobytes())
            count += 1

    finally:
        cap.release()
        process.stdin.close()
        process.wait()

    if process.returncode != 0 or count != 30:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed validation: {video}, frames={count}"
        )

    print(f"{clip_id}: {scene} - {count} frames saved")

print("ROI overlay generation completed.")
