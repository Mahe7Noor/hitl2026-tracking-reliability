import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from evaluate_tracking import (
    ROOT, D2, SCENES,
    read_ground_truth,
    make_similarity_matrix,
    _valid_hungarian
)

OUTPUT = D2 / "results/visual_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)


def draw_box(image, box, color, label):

    x, y, w, h, angle = map(float, box)

    rect = (
        (x, y),
        (w, h),
        float(np.rad2deg(angle))
    )

    points = cv2.boxPoints(rect).astype(np.int32)

    cv2.polylines(
        image, [points], True, color, 2
    )

    cv2.putText(
        image,
        label,
        tuple(points[0]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )


for scene, folder in SCENES.items():

    pred_dir = D2 / "predictions" / scene
    raw_dir = ROOT / "Wepdtof_raws" / folder

    tracks = pd.read_csv(pred_dir / "tracks.csv")
    mapping = pd.read_csv(pred_dir / "frame_mapping.csv")

    refs = read_ground_truth(
        raw_dir / "annotations"
    )

    sample_frames = [
        1,
        len(mapping) // 2,
        len(mapping)
    ]

    for frame in sample_frames:

        row = mapping.loc[
            mapping.frame == frame
        ].iloc[0]

        filename = row.filename

        image = cv2.imread(
            str(raw_dir / "images" / filename)
        )

        if image is None:
            raise RuntimeError(filename)

        anns = refs[Path(filename).stem]

        gt = np.array(
            [a["bbox"] for a in anns],
            dtype=float
        ).reshape(-1, 5)

        gt[:, 4] = np.deg2rad(gt[:, 4])

        pred = tracks.loc[
            tracks.frame == frame
        ]

        boxes = pred[
            ["cx", "cy", "width",
             "height", "angle_radians"]
        ].to_numpy(float)

        sims = make_similarity_matrix(gt, boxes)
        pairs = _valid_hungarian(sims, 0.5)

        matched_gt = {i for i, j, s in pairs}
        matched_pred = {j for i, j, s in pairs}

        gt_view = image.copy()
        pred_view = image.copy()

        for i, box in enumerate(gt):

            color = (
                (0, 255, 0) if i in matched_gt
                else (0, 165, 255)
            )

            draw_box(
                gt_view, box, color,
                f"GT {anns[i]['person_id']}"
            )

        for j, box in enumerate(boxes):

            color = (
                (0, 255, 0) if j in matched_pred
                else (0, 0, 255)
            )

            draw_box(
                pred_view, box, color,
                f"ID {pred.iloc[j].track_id}"
            )

        combined = np.hstack(
            [gt_view, pred_view]
        )

        path = OUTPUT / f"{scene}_{frame:06d}.jpg"

        cv2.imwrite(str(path), combined)

        print(
            scene, frame,
            "TP:", len(pairs),
            "FP:", len(boxes) - len(pairs),
            "FN:", len(gt) - len(pairs),
            flush=True
        )

print("Saved validation images to:", OUTPUT)
