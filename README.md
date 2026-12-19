# Human-in-the-Loop Active Learning for Reliable Person Detection and Tracking in Overhead Fisheye Videos

**HSBI · HITL Machine Learning · 2026**  
**Team:** 1 member
**Deliverable 1:** [Main Active Learning notebook](active_learning/01_active_learning_tracking_reliability.ipynb) · [Data audit](active_learning/00_data_audit.ipynb)

## Project overview

Our broader project explores how human feedback and Active Learning can support person detection and tracking in overhead fisheye videos while reducing annotation effort. **Deliverable 1** compares four sampling strategies for training a classifier to flag *ground-truth-unmatched person detections*. Identity preservation is the longer-term motivation, **not a measured outcome of this deliverable**.

**Research question:** Under a fixed annotation budget, how do uncertainty, diversity, and representative sampling compare with random sampling in identifying unmatched person detections?

## Pipeline and labels

1. A fine-tuned **HABBOF YOLO-OBB** model detects people using rotated bounding boxes.
2. **ByteTrack** associates predictions across frames and supplies temporal information (track age, motion and gaps).
3. We extract **11 features** from each tracked detection and train a **Logistic Regression** reliability classifier.
4. Predicted boxes are matched to WEPDTOF ground-truth boxes from the same frame using **oriented IoU ≥ 0.50** and **one-to-one Hungarian assignment**: `1 = matched`, `0 = unmatched`.
5. The **simulated annotation oracle** reveals those existing reference labels only when an Active Learning policy selects a sample.

The classifier evaluates **box matching, not the correctness of track IDs**. Unmatched predictions may be duplicates or poorly localized boxes; completely missed people are not represented in its input rows.

## Experimental setup
Webdtof Dataset: https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof

| Setting | Value |
|---|---|
| Data | WEPDTOF Repair Store: 947 frames, 13,123 tracked detections |
| Partitions | Train: frames 1–620; excluded: 621–699; test: 700–947 |
| Classifier | Class-weighted Logistic Regression, median imputation and standardization |
| Strategies | Random, Uncertainty, Diversity, Representative |
| Label budget | 20 initial labels (10 per class) + 20 per round × 6 rounds = **140** |
| Repetitions | **5 seeds** (11, 22, 33, 44, 55) |
| Evaluation | Unmatched-class Average Precision (AP); supplementary F1 |

All four policies use the same initial labeled examples per seed, model, labeling budget and held-out test set. Learning-curve lines show five-seed means; shading denotes **±1 sample standard deviation**.

### Final results — full 947-frame experiment

| Strategy | Mean final AP | SD |
|---|---:|---:|
| **Representative** | **0.9885** | 0.0032 |
| Random | 0.9852 | 0.0020 |
| Uncertainty | 0.9836 | 0.0068 |
| Diversity | 0.9644 | 0.0115 |

Representative has a **small** final advantage over random (~0.33 percentage points); uncertainty is similar to random, while diversity performs worse. The [main notebook](active_learning/01_active_learning_tracking_reliability.ipynb) contains learning curves, an optional confidence-only reference, and detailed discussion. These results do **not** demonstrate improved YOLO detections or ByteTrack identities.

## Repository contents

```text
active_learning/   # Main experiment notebook and data audit
src/reliability_al/ # Feature extraction, labeling, classifier and policies
scripts/           # Build labels, run experiments, audit, submission checks
tests/             # Automated tests
results/full/      # Saved full experiment figures and summary results
requirements.txt   # Dependencies
```

Large WEPDTOF images/annotations, model weights and videos are not included. Their sources and expected locations are described below.

## Reproduce on HSBI yourAI

Requires Python 3.9+ with dependencies from `requirements.txt`. With the WEPDTOF Repair Store annotations and previously generated YOLO + ByteTrack outputs under the same `Wepdtof/` parent directory:

```bash
cd /home/mnoor1/person_tracking/Wepdtof/hitl2026-tracking-reliability
source ../.venv_yolo26/bin/activate
# If needed: python -m pip install -r requirements.txt

# Only if data/real/repair_store_reliability.csv.gz is missing:
python scripts/build_reliability_labels.py \
  --tracks ../runs/track/habbof_finetuned_repair_store_v2/tracks.csv \
  --annotations ../Wepdtof_raws/repair_store/annotations \
  --mapping ../runs/track/habbof_finetuned_repair_store_v2/frame_mapping.csv \
  --scene repair_store --require-all-frames \
  --output data/real/repair_store_reliability.csv.gz

# Only if full experiment results are missing:
python scripts/run_experiments.py \
  --dataset data/real/repair_store_reliability.csv.gz \
  --out results/full --rounds 6 --batch-size 20

python -m pytest -q
python scripts/check_deliverable.py
```

Open both notebooks in JupyterLab, select the project Python kernel, run all cells, confirm **`DATA MODE: FULL`**, and save the outputs before committing. The original data and tracker outputs must be obtained or generated separately; the repository does not download them automatically.

## Limitations and next steps

Results come from **one video scene** with a temporal train/test split. Labels depend on the IoU threshold and matching quality; AP is not tracking identity accuracy. The simulated oracle is not a real human study. Future work may introduce human box corrections (e.g. through CVAT), retrain the reliability classifier, and assess whether corrected annotations can improve YOLO and downstream ByteTrack performance. Those improvements have **not yet been demonstrated**.






## Deliverable 2 — Human Annotation and Quality Evaluation

The Deliverable 1 detection reliability study was extended to clip-level assessment of both detection and tracking errors. The same frozen HABBOF YOLO-OBB detector fine-tuned on WEPDTOF and ByteTrack were used and evaluated against actual WEPDTOF boxes and person IDs across Repair Store, Exhibition, Jewelry Store, Jewelry Store 2 and Tech Store.

### Deliverables

- [Annotation specification](deliverable_2/annotation/annotation_specification.md)
- [Label Studio project](https://punch-thee-abdomen.ngrok-free.dev/projects/1/)
- [Label Studio interface configuration](deliverable_2/annotation/labeling_interface.xml)
- [Pilot analysis](deliverable_2/notebooks/01_pilot_analysis.ipynb)
- [Annotation quality evaluation](deliverable_2/notebooks/02_annotation_quality.ipynb)
- [Pseudonymized annotation sample (JSON)](deliverable_2/annotation/exports/final_annotations.json)
- [Anonymized human judgments](deliverable_2/results/annotation_quality/human_judgments.csv)
- [Pairwise agreement](deliverable_2/results/annotation_quality/pairwise_agreement.csv)
- [Majority votes](deliverable_2/results/annotation_quality/majority_votes.csv)
- [Reference-proxy comparison](deliverable_2/results/annotation_quality/proxy_comparison.csv)
- [Baseline tracking evaluation (ROI-aware)](deliverable_2/results_roi/baseline_metrics.csv)

The Label Studio link is hosted temporarily through ngrok; access depends on the local server remaining online. The exported data, exact XML configuration and executed notebooks provide a persistent record. Raw exports containing personal details are not public.

### Results

A total of 60 unique judgments were collected from three annotators across 20 clips (100% of the planned judgments, three per clip). Six duplicate worker/clip submissions were resolved by retaining the latest response. There were no missing fields or invalid/very short durations; one reliable assessment with reported errors was flagged for review.

Mean pairwise agreement including uncertainty was 80.0% for false positives (mean Cohen's kappa 0.500), 65.0% for false negatives (0.339), 56.7% for localization (0.026), 53.3% for identity switches (0.160), and 53.3% for fragmentation (0.251). Overall reliability agreement was 61.7% (0.225). Majority votes agreed with evaluator-derived proxies on 80.0% of 20 decisive FP judgments, 68.4% of 19 FN judgments, and 47.4% of 19 candidate identity-switch judgments. Majority voting did not consistently exceed the best individual annotator in unpaired proxy comparisons.

Ambiguous cases were retained rather than forcing consensus. All selected clips contained evaluator-defined FP and FN events, limiting assessment of specificity. The project author conducted the self-pilot and participated in final annotation, which may introduce familiarity bias. The error-enriched sample limited generalization; proxy agreement was not treated as true visual-label accuracy, and no improvement in HOTA, MOTA or IDF1 was demonstrated.

### Reproduce the analysis

From the repository root, enter the `deliverable_2` directory and run the notebooks using Python 3.11 with Jupyter, pandas, numpy and scikit-learn:

```bash
cd deliverable_2
python3.11 -m venv .venv_analysis
source .venv_analysis/bin/activate
python -m pip install jupyter pandas numpy scikit-learn matplotlib
jupyter notebook
```

The quality notebook expects the full Label Studio-format annotation JSON at `annotation/exports/final_annotations.json` and the clip metadata at `clips/clip_selection.csv`. Use a pseudonymized copy of the JSON for public reproduction, retaining clip IDs, annotator IDs and categorical choices. The raw original remains private. Run the pilot and quality notebooks and save their outputs.

### Future work

The optional hybrid routing experiment was deferred. Future work will investigate prediction-only confidence features and targeted review using an independent validation set. Direct correction of bounding boxes and identities, retraining and re-evaluation of tracking metrics remain future work.
