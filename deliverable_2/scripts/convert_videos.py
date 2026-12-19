from pathlib import Path
import subprocess
import imageio_ffmpeg

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
root = Path("deliverable_2/clips")

count = 0

for category in ["original", "predicted"]:

    source = root / category
    target = root / "h264" / category

    target.mkdir(parents=True, exist_ok=True)

    for video in sorted(source.glob("*.mp4")):

        output = target / video.name

        subprocess.run([
            ffmpeg,
            "-y",
            "-loglevel", "error",
            "-i", str(video),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-threads", "4",
            "-movflags", "+faststart",
            "-an",
            str(output)
        ], check=True)

        count += 1

        print(
            f"[{count}/60] {category}/{video.name}",
            flush=True
        )

assert count == 60

print("All 60 videos converted successfully.")
