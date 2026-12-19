import cv2
import sys
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D2 = ROOT / "deliverable_2"

sys.path.insert(
    0, str(ROOT / "hitl2026-tracking-reliability/src")
)

sys.path.insert(
    0, str(D2 / "external/TrackEval")
)

from reliability_al.data import oriented_iou, _valid_hungarian
from trackeval.metrics import HOTA, CLEAR, Identity


SCENES = {
    "repair_store": "repair_store",
    "exhibition": "exibition",
    "jewelry_store": "jewelry_store",
    "jewelry_store_2": "jewelry_store_2",
    "tech_store": "tech_store"
}

THRESHOLD = 0.5
RESULTS = D2 / "results_roi"
RESULTS.mkdir(exist_ok=True)

frame_results = []
matched_results = []
error_results = []


def read_ground_truth(folder):
    """Support individual and combined JSON annotations."""

    refs = defaultdict(list)

    for path in sorted(folder.glob("*.json")):

        data = json.loads(path.read_text())

        if "image" in data:
            key = Path(data["image"]["file_name"]).stem
            refs[key].extend(data["annotations"])

        else:
            image_lookup = {
                str(im["id"]): Path(im["file_name"]).stem
                for im in data.get("images", [])
                if "id" in im and "file_name" in im
            }

            for ann in data["annotations"]:
                image_id = str(ann["image_id"])

                key = image_lookup.get(
                    image_id, Path(image_id).stem
                )

                refs[key].append(ann)

    if not refs:
        raise ValueError(f"No annotations found: {folder}")

    return refs


def make_similarity_matrix(gt, pred):
    """Calculate rotated IoU for all GT-prediction pairs."""

    sims = np.zeros((len(gt), len(pred)))

    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            sims[i, j] = oriented_iou(g, p)

    return sims


def evaluate_scene(scene, folder):

    print(f"\n===== Evaluating {scene} =====", flush=True)

    pred_dir = D2 / "predictions" / scene

    tracks = pd.read_csv(pred_dir / "tracks.csv")

    # Apply ROI filtering
    roi_path = next(
        (ROOT / "Wepdtof_raws" / folder / "roi_maps").glob("*.png")
    )

    mask = cv2.imread(str(roi_path), 0)

    if mask is None:
        raise ValueError(f"Cannot read ROI mask: {roi_path}")

    h, w = mask.shape

    def inside_roi(x, y):
        x, y = int(round(x)), int(round(y))
        return (
            0 <= x < w and
            0 <= y < h and
            mask[y, x] == 255
        )

    before = len(tracks)

    keep = [
        inside_roi(x, y)
        for x, y in zip(tracks.cx, tracks.cy)
    ]

    tracks = tracks.loc[keep].copy()

    print("Predictions before ROI:", before)
    print("Predictions after ROI:", len(tracks))
    print("Excluded predictions:", before - len(tracks))

    mapping = pd.read_csv(pred_dir / "frame_mapping.csv")

    gt_refs = read_ground_truth(
        ROOT / "Wepdtof_raws" / folder / "annotations"
    )

    mapping = mapping.sort_values("frame")

    expected = {
        Path(name).stem for name in mapping.filename
    }

    missing = expected - set(gt_refs)
    extra = set(gt_refs) - expected

    if missing or extra:
        raise ValueError(
            f"{scene}: Missing GT frames={len(missing)}, "
            f"Extra GT frames={len(extra)}"
        )

    if tracks.duplicated(["frame", "track_id"]).any():
        raise ValueError(f"{scene}: Duplicate predicted IDs")

    gt_id_map = {}
    tracker_id_map = {}

    gt_ids = []
    tracker_ids = []
    similarity_scores = []

    previous_match = {}
    frame_groups = dict(tuple(tracks.groupby("frame")))

    for row in mapping.itertuples(index=False):

        frame = row.frame
        filename = row.filename
        key = Path(filename).stem

        anns = gt_refs[key]

        predictions = frame_groups.get(
            frame, tracks.iloc[0:0]
        )

        gt_boxes = np.array(
            [a["bbox"] for a in anns],
            dtype=float
        ).reshape(-1, 5)

        if len(gt_boxes):
            gt_boxes[:, 4] = np.deg2rad(gt_boxes[:, 4])

        pred_boxes = predictions[
            ["cx", "cy", "width", "height", "angle_radians"]
        ].to_numpy(float)

        for boxes in (gt_boxes, pred_boxes):
            if not np.isfinite(boxes).all():
                raise ValueError(f"Invalid box: {filename}")

            if (boxes[:, 2:4] <= 0).any():
                raise ValueError(f"Invalid dimensions: {filename}")

        if any(a.get("person_id") is None for a in anns):
            raise ValueError(f"Missing person ID: {filename}")

        original_gt_ids = [
            str(a["person_id"]) for a in anns
        ]

        original_pred_ids = [
            int(x) for x in predictions.track_id
        ]

        if len(set(original_gt_ids)) != len(original_gt_ids):
            raise ValueError(f"Duplicate GT identity: {filename}")

        current_gt_ids = [
            gt_id_map.setdefault(x, len(gt_id_map))
            for x in original_gt_ids
        ]

        current_pred_ids = [
            tracker_id_map.setdefault(x, len(tracker_id_map))
            for x in original_pred_ids
        ]

        sims = make_similarity_matrix(
            gt_boxes, pred_boxes
        )

        gt_ids.append(
            np.asarray(current_gt_ids, dtype=int)
        )

        tracker_ids.append(
            np.asarray(current_pred_ids, dtype=int)
        )

        similarity_scores.append(sims)

        # Detection-level matching for annotation candidates.
        pairs = _valid_hungarian(sims, THRESHOLD)

        matched_gt = set()
        matched_pred = set()
        switches = 0

        for i, j, score in pairs:

            gid = original_gt_ids[i]
            pid = original_pred_ids[j]

            matched_gt.add(i)
            matched_pred.add(j)

            matched_results.append({
                "scene": scene,
                "frame": frame,
                "filename": filename,
                "gt_id": gid,
                "predicted_id": pid,
                "iou": score
            })

            if gid in previous_match:
                if previous_match[gid] != pid:

                    switches += 1

                    error_results.append({
                        "scene": scene,
                        "frame": frame,
                        "filename": filename,
                        "error": "candidate_id_switch",
                        "gt_id": gid,
                        "predicted_id": pid,
                        "previous_id": previous_match[gid]
                    })

            previous_match[gid] = pid

        for i in range(len(gt_boxes)):

            if i not in matched_gt:

                error_results.append({
                    "scene": scene,
                    "frame": frame,
                    "filename": filename,
                    "error": "FN",
                    "gt_id": original_gt_ids[i]
                })

        for j in range(len(pred_boxes)):

            if j not in matched_pred:

                error_results.append({
                    "scene": scene,
                    "frame": frame,
                    "filename": filename,
                    "error": "FP",
                    "predicted_id": original_pred_ids[j]
                })

        tp = len(pairs)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp

        frame_results.append({
            "scene": scene,
            "frame": frame,
            "source_frame_index": row.source_frame_index,
            "filename": filename,
            "gt_boxes": len(gt_boxes),
            "predicted_boxes": len(pred_boxes),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "candidate_IDSW": switches
        })

        if frame % 100 == 0:
            print(f"Processed frame {frame}", flush=True)

    # TrackEval input structure.
    data = {
        "num_timesteps": len(mapping),
        "num_gt_ids": len(gt_id_map),
        "num_tracker_ids": len(tracker_id_map),
        "num_gt_dets": sum(map(len, gt_ids)),
        "num_tracker_dets": sum(map(len, tracker_ids)),
        "gt_ids": gt_ids,
        "tracker_ids": tracker_ids,
        "similarity_scores": similarity_scores
    }

    hota = HOTA().eval_sequence(data)
    clear = CLEAR().eval_sequence(data)
    identity = Identity().eval_sequence(data)

    result = {
        "scene": scene,
        "frames": len(mapping),
        "GT_boxes": data["num_gt_dets"],
        "predicted_boxes": data["num_tracker_dets"],
        "GT_IDs": len(gt_id_map),
        "predicted_IDs": len(tracker_id_map),

        "HOTA": np.mean(hota["HOTA"]) * 100,
        "DetA": np.mean(hota["DetA"]) * 100,
        "AssA": np.mean(hota["AssA"]) * 100,

        "IDF1": identity["IDF1"] * 100,
        "IDP": identity["IDP"] * 100,
        "IDR": identity["IDR"] * 100,

        "MOTA": clear["MOTA"] * 100,
        "MOTP": clear["MOTP"] * 100,
        "Precision": clear["CLR_Pr"] * 100,
        "Recall": clear["CLR_Re"] * 100,

        "TP": clear["CLR_TP"],
        "FP": clear["CLR_FP"],
        "FN": clear["CLR_FN"],
        "IDSW": clear["IDSW"],
        "Frag": clear["Frag"]
    }

    print(pd.Series(result).to_string())

    return result


def main():

    results = []

    for scene, folder in SCENES.items():

        result = evaluate_scene(scene, folder)
        results.append(result)

    pd.DataFrame(results).to_csv(
        RESULTS / "baseline_metrics.csv", index=False
    )

    pd.DataFrame(frame_results).to_csv(
        RESULTS / "frame_metrics.csv", index=False
    )

    pd.DataFrame(matched_results).to_csv(
        RESULTS / "matched_detections.csv", index=False
    )

    pd.DataFrame(error_results).to_csv(
        RESULTS / "tracking_errors.csv", index=False
    )

    config = {
        "scenes": SCENES,
        "iou_type": "rotated_rectangle",
        "detection_iou_threshold": THRESHOLD,
        "roi_filtering": True,
        "roi_rule": "prediction_center_inside_white_mask",
        "ground_truth_modified": False,
        "evaluation": "TrackEval",
        "gt_angle_unit": "degrees",
        "prediction_angle_unit": "radians",
        "error_events": "Hungarian matching candidates"
    }

    (RESULTS / "evaluation_config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("\nAll evaluations completed.")
    print(pd.DataFrame(results).round(2).to_string(index=False))
    print("\nResults saved to:", RESULTS)


if __name__ == "__main__":
    main()
