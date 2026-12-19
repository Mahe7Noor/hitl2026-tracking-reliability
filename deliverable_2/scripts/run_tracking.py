#!/usr/bin/env python3
"""Run frozen YOLO-OBB + ByteTrack on one WEPDTOF sequence.

Outputs an annotated MP4, OBB track CSV, 1-based frame mapping, and run metadata.
Does not train YOLO or compute tracking accuracy metrics. Ground-truth identities
are not used during tracking. The class label must be the single class 'person'.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2


def indexed_frames(image_dir: Path, scene: str):
    """Return strictly consecutive, numerically ordered scene images."""
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    pattern = re.compile(rf"{re.escape(scene)}_(\d+)\.(?:jpg|jpeg|png)$", re.I)
    indexed = []
    for path in image_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            indexed.append((int(match.group(1)), path))
    indexed.sort(key=lambda item: item[0])
    if not indexed:
        raise RuntimeError(f"No {scene}_NNNNNN image files in {image_dir}")
    numbers = [x[0] for x in indexed]
    if len(numbers) != len(set(numbers)):
        raise RuntimeError("Duplicate source frame numbers; check filename extensions")
    for prev, current in zip(numbers, numbers[1:]):
        if current != prev + 1:
            raise RuntimeError(f"Nonconsecutive frame numbers: {prev} -> {current}")
    return indexed


def sha256_file(path: Path):
    """Return a checksum to identify the exact frozen detector used."""
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--frames', type=Path, required=True,
                        help='One scene/images/ folder with scene_NNNNNN.jpg frames')
    parser.add_argument('--output', type=Path, required=True,
                        help='New EMPTY output directory for this independent run')
    parser.add_argument('--scene', default='repair_store')
    parser.add_argument('--device', default='0', help='CUDA index 0, or cpu')
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--conf', type=float, default=0.10)
    parser.add_argument('--iou', type=float, default=0.70)
    parser.add_argument('--fps', type=float, default=10.0,
                        help='MP4 playback speed only; not ground-truth frame rate')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='For pilot runs only; 0 means all frames')
    args = parser.parse_args()

    args.weights = args.weights.expanduser().resolve()
    args.frames = args.frames.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")
    if args.max_frames < 0 or args.fps <= 0:
        parser.error('max-frames must be nonnegative and fps positive')
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error('conf and iou must be in [0, 1]')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory is not empty: {args.output}. Use a new output path.")

    indexed = indexed_frames(args.frames, args.scene)
    if args.max_frames:
        indexed = indexed[:args.max_frames]

    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    if args.device.lower() != 'cpu' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Run inside your allocated GPU compute node.')
    model = YOLO(str(args.weights))
    if model.task != 'obb':
        parser.error(f"Expected an OBB model, got task={model.task}")
    if len(model.names) != 1 or str(model.names[0]).lower() != 'person':
        parser.error(f"Expected one 'person' class at index 0; got {model.names}")

    first = cv2.imread(str(indexed[0][1]))
    if first is None:
        raise RuntimeError(f"Cannot read first frame: {indexed[0][1]}")
    height, width = first.shape[:2]

    args.output.mkdir(parents=True, exist_ok=True)
    video_path = args.output / f'{args.scene}_bytetrack.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'),
                             args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create MP4: {video_path}")

    # Archive ByteTrack's effective configuration for reproducibility.
    import ultralytics
    tracker_cfg_path = Path(ultralytics.__file__).parent / 'cfg' / 'trackers' / 'bytetrack.yaml'
    if tracker_cfg_path.exists():
        shutil.copyfile(tracker_cfg_path, args.output / 'bytetrack_config.yaml')

    count = 0
    tracked_boxes = 0
    unique_ids = set()
    try:
        with (args.output / 'tracks.csv').open('w', newline='', encoding='utf-8') as t_file, \
             (args.output / 'frame_mapping.csv').open('w', newline='', encoding='utf-8') as m_file:
            track_out = csv.writer(t_file)
            mapping_out = csv.writer(m_file)
            track_out.writerow(['frame', 'source_frame_index', 'filename', 'track_id',
                                'cx', 'cy', 'width', 'height', 'angle_radians', 'confidence'])
            mapping_out.writerow(['frame', 'source_frame_index', 'filename'])

            for frame_no, (source_no, image_path) in enumerate(indexed, start=1):
                image = cv2.imread(str(image_path))
                if image is None:
                    raise RuntimeError(f"Unreadable image {image_path}")
                if image.shape[:2] != (height, width):
                    raise RuntimeError(f"Image dimension mismatch: {image_path}")
                result = model.track(source=image, tracker='bytetrack.yaml',
                                     persist=True, imgsz=args.imgsz, conf=args.conf,
                                     iou=args.iou, classes=[0], device=args.device,
                                     verbose=False)[0]
                if result.obb is None:
                    raise RuntimeError('Expected result.obb, but model returned no OBB container.')
                mapping_out.writerow([frame_no, source_no, image_path.name])
                if result.obb.id is not None:
                    ids = result.obb.id.int().cpu().tolist()
                    boxes = result.obb.xywhr.cpu().tolist()
                    scores = result.obb.conf.cpu().tolist()
                    for tid, box, conf in zip(ids, boxes, scores):
                        track_out.writerow([frame_no, source_no, image_path.name,
                                            tid, *[float(v) for v in box], float(conf)])
                        unique_ids.add(tid)
                        tracked_boxes += 1
                plot = result.plot()
                writer.write(plot)
                count = frame_no
                if count == 1 or count % 100 == 0 or count == len(indexed):
                    print(f"[{count}/{len(indexed)}] tracked boxes: {tracked_boxes}, "
                          f"unique IDs: {len(unique_ids)}", flush=True)
    finally:
        writer.release()

    metadata = {
        'scene': args.scene, 'detector': str(args.weights),
        'detector_sha256': sha256_file(args.weights),
        'detector_task': model.task, 'classes': model.names,
        'tracker': 'bytetrack.yaml', 'ultralytics_version': ultralytics_version,
        'torch_version': torch.__version__, 'source_images': str(args.frames),
        'image_size_px': [width, height], 'num_frames': count,
        'first_source_frame_index': indexed[0][0],
        'last_source_frame_index': indexed[-1][0],
        'tracked_boxes': tracked_boxes, 'unique_predicted_track_ids': len(unique_ids),
        'imgsz': args.imgsz, 'conf': args.conf, 'iou': args.iou,
        'device': args.device, 'fps_playback_only': args.fps,
        'ground_truth_used_during_tracking': False,
        'roi_mask_applied': False, 'tracking_metrics_evaluated': False,
    }
    (args.output / 'run_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nFinished ByteTrack baseline')
    print(' Video:   ', video_path)
    print(' Tracks:  ', args.output / 'tracks.csv')
    print(' Mapping: ', args.output / 'frame_mapping.csv')
    print(' Config:  ', args.output / 'run_config.json')
    print('IMPORTANT: No GT-based tracking metrics calculated. This is baseline inference only.')


if __name__ == '__main__':
    run()
