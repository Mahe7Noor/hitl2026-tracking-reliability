from pathlib import Path
import cv2
import numpy as np
import pandas as pd

D2 = Path("deliverable_2")
RAW = Path("Wepdtof_raws")

selection = pd.read_csv(
    D2 / "clips/clip_selection.csv"
)

FPS = 10

SCENES = {
    "repair_store": "repair_store",
    "exhibition": "exibition",
    "jewelry_store": "jewelry_store",
    "jewelry_store_2": "jewelry_store_2",
    "tech_store": "tech_store"
}

original_dir = D2 / "clips/original"
predicted_dir = D2 / "clips/predicted"

original_dir.mkdir(parents=True, exist_ok=True)
predicted_dir.mkdir(parents=True, exist_ok=True)


def draw_prediction(image, row):

    rect = (
        (float(row.cx), float(row.cy)),
        (float(row.width), float(row.height)),
        float(np.rad2deg(row.angle_radians))
    )

    points = cv2.boxPoints(rect).astype(np.int32)

    tid = int(row.track_id)

    rng = np.random.default_rng(tid)

    color = tuple(
        int(x) for x in rng.integers(80, 256, size=3)
    )

    cv2.polylines(
        image, [points], True, color, 2
    )

    cv2.putText(
        image,
        f"ID {tid}",
        tuple(points[0]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


for clip in selection.itertuples(index=False):

    scene = clip.scene

    raw_dir = RAW / SCENES[scene]

    pred_dir = D2 / "predictions" / scene

    mapping = pd.read_csv(
        pred_dir / "frame_mapping.csv"
    )

    tracks = pd.read_csv(
        pred_dir / "tracks.csv"
    )

    mask_path = next(
        (raw_dir / "roi_maps").glob("*.png")
    )

    mask = cv2.imread(str(mask_path), 0)

    if mask is None:
        raise RuntimeError(f"Cannot read {mask_path}")

    h, w = mask.shape

    frames = mapping[
        mapping.frame.between(
            clip.start_frame,
            clip.end_frame
        )
    ].sort_values("frame")

    assert len(frames) == 30

    original_path = (
        original_dir / f"{clip.clip_id}.mp4"
    )

    predicted_path = (
        predicted_dir / f"{clip.clip_id}.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    raw_writer = cv2.VideoWriter(
        str(original_path), fourcc, FPS, (w, h)
    )

    pred_writer = cv2.VideoWriter(
        str(predicted_path), fourcc, FPS, (w, h)
    )

    try:

        if not raw_writer.isOpened():
            raise RuntimeError(original_path)

        if not pred_writer.isOpened():
            raise RuntimeError(predicted_path)

        for frame in frames.itertuples(index=False):

            image = cv2.imread(
                str(raw_dir / "images" / frame.filename)
            )

            if image is None:
                raise RuntimeError(frame.filename)

            if image.shape[:2] != mask.shape:
                raise ValueError("Image and ROI size mismatch")

            prediction_image = image.copy()

            detections = tracks[
                tracks.frame == frame.frame
            ]

            for detection in detections.itertuples(
                index=False
            ):

                x = int(round(detection.cx))
                y = int(round(detection.cy))

                # Same ROI rule as our evaluation.
                if not (0 <= x < w and 0 <= y < h):
                    continue

                if mask[y, x] != 255:
                    continue

                draw_prediction(
                    prediction_image, detection
                )

            raw_writer.write(image)
            pred_writer.write(prediction_image)

    finally:

        raw_writer.release()
        pred_writer.release()

    print(
        clip.clip_id,
        scene,
        f"Frames {clip.start_frame}-{clip.end_frame}",
        "Original + Predicted saved",
        flush=True
    )

print("\nAll 30 paired clips generated.")
