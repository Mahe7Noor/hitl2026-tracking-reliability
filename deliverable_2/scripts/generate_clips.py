from pathlib import Path
import cv2
import pandas as pd

D2 = Path("deliverable_2")

selection = pd.read_csv(
    D2 / "clips/clip_selection.csv"
)

output = D2 / "clips/videos"
output.mkdir(parents=True, exist_ok=True)

for row in selection.itertuples(index=False):

    source = (
        D2 / "predictions" / row.scene /
        f"{row.scene}_bytetrack.mp4"
    )

    target = output / f"{row.clip_id}.mp4"

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(target),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot write {target}")

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        int(row.start_frame) - 1
    )

    expected = int(
        row.end_frame - row.start_frame + 1
    )

    count = 0

    try:
        for _ in range(expected):

            success, frame = cap.read()

            if not success:
                break

            writer.write(frame)
            count += 1

    finally:
        cap.release()
        writer.release()

    if count != expected:
        raise RuntimeError(
            f"{row.clip_id}: Expected {expected}, got {count}"
        )

    print(
        row.clip_id,
        row.scene,
        f"Frames {row.start_frame}-{row.end_frame}",
        f"Saved {count} frames"
    )

print("\nAll 30 clips generated successfully.")
