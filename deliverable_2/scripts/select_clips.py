from pathlib import Path
import numpy as np
import pandas as pd

D2 = Path("deliverable_2")

data = pd.read_csv(
    D2 / "results_roi/frame_metrics.csv"
)

CLIP_LENGTH = 30

rng = np.random.default_rng(42)

selected = []

for scene, group in data.groupby("scene"):

    group = group.sort_values("frame")
    windows = []

    for start in range(
        1, int(group.frame.max()) - CLIP_LENGTH + 2,
        CLIP_LENGTH
    ):

        end = start + CLIP_LENGTH - 1

        clip = group[
            group.frame.between(start, end)
        ]

        if len(clip) != CLIP_LENGTH:
            continue

        tp = clip.TP.sum()
        fp = clip.FP.sum()
        fn = clip.FN.sum()

        windows.append({
            "scene": scene,
            "start_frame": start,
            "end_frame": end,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "candidate_IDSW": clip.candidate_IDSW.sum(),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "reliability": tp / max(tp + fp + fn, 1),
            "fp_rate": fp / max(tp + fp, 1),
            "fn_rate": fn / max(tp + fn, 1)
        })

    pool = pd.DataFrame(windows)

    def choose(column, category):

        global pool

        idx = pool[column].idxmax()

        row = pool.loc[idx].to_dict()
        row["selection_category"] = category

        selected.append(row)
        pool = pool.drop(idx)

    choose("reliability", "high_reliability")
    choose("reliability", "high_reliability")

    choose("fp_rate", "high_FP")
    choose("fn_rate", "high_FN")

    if pool.candidate_IDSW.max() > 0:
        choose("candidate_IDSW", "candidate_IDSW")
    else:
        choose("fn_rate", "additional_missed_detections")

    idx = rng.choice(pool.index.to_numpy())

    row = pool.loc[idx].to_dict()
    row["selection_category"] = "random"
    selected.append(row)

    print(scene, ": 6 clips selected")

result = pd.DataFrame(selected)

result = result.sample(
    frac=1, random_state=42
).reset_index(drop=True)

result.insert(
    0, "clip_id",
    [f"clip_{i:03d}" for i in range(1, len(result)+1)]
)

output = D2 / "clips/clip_selection.csv"

result.to_csv(output, index=False)

print("\nTotal clips:", len(result))
print(result.round(3).to_string(index=False))
print("\nSaved:", output)
