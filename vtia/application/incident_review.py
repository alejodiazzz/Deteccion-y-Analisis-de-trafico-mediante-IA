"""Offline dual-model review. Deliberately independent of dispatch and MQTT."""

import csv
import json
from pathlib import Path
import cv2

from vtia.domain.incident_persistence import Persistence

CLASSES = {"accident": "Accident", "rollover": "overturned_vehicle"}


def load_models(root, vehicle_weights="yolo26n.pt"):
    from ultralytics import YOLO

    models = {}
    for task, expected in CLASSES.items():
        path = root / task / "weights" / "best.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = YOLO(str(path))
        if model.names != {0: expected}:
            raise ValueError(f"{path}: expected {expected}, got {model.names}")
        models[task] = model
    if vehicle_weights is not None:
        from vtia.application.incident_tracks import vehicle_model

        models["vehicle"] = vehicle_model(vehicle_weights)
    return models


def batches(cap, stride):
    batch = []
    n = 0
    while cap.grab():
        if n % stride == 0:
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {n}")
            batch.append((n, image))
            if len(batch) == 4:
                yield batch
                batch = []
        n += 1
    if batch:
        yield batch


def rider_pass(path, model, fps, total):
    from vtia.domain.rider_impact import RiderImpact

    detector = RiderImpact()
    cap = cv2.VideoCapture(str(path))
    fast = max(1, round(fps / 10))
    slow = max(fast, round(fps / 5))
    samples = 0
    try:
        for i in range(total):
            if not cap.grab():
                raise ValueError(f"Cannot decode frame {i}")
            t = round(i / fps, 3)
            if i % (fast if t <= detector.burst_until else slow):
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot retrieve frame {i}")
            result = model.predict(
                im,
                imgsz=960,
                rect=True,
                conf=0.08,
                classes=[0, 2, 3, 5, 7],
                verbose=False,
            )[0]
            detector.update(t, result.boxes.data.tolist())
            samples += 1
    finally:
        cap.release()
    return detector.events, samples


def review(
    path,
    models,
    out,
    hz=4,
    conf=0.36,
    rollover_conf=0.086,
    calibration=None,
    strict_motion=False,
):
    # Peak F1 on ensayo_01 validation curves, for offline exploration only.
    thresholds = {"accident": conf, "rollover": rollover_conf}
    if not all(0 < t <= 1 for t in thresholds.values()) or not 1 <= hz <= 60:
        raise ValueError("Invalid confidence or sampling rate")
    path = Path(path)
    out.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(path))
    vehicle = models.get("vehicle")
    if strict_motion and vehicle is None:
        cap.release()
        raise ValueError("Strict motion requires vehicle weights")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    models = {k: v for k, v in models.items() if k in CLASSES}
    trackers = {name: Persistence() for name in models}
    events = {name: 0 for name in models}
    hits = {name: 0 for name in models}
    samples = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps >= 1:
            raise ValueError(f"Cannot open {path}")
        size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        plane = None
        if calibration is not None:
            from vtia.domain.ground_plane import GroundPlane

            if vehicle is None:
                raise ValueError("Calibration requires ByteTrack")
            plane = GroundPlane.load(
                Path(calibration).read_text(encoding="utf-8-sig"), size
            )
        stride = max(1, round(fps / hz))
        source = batches(cap, stride)
        tracks = None
        if vehicle is not None:
            from vtia.application.incident_tracks import track_batches

            tracks = out / "tracks" / (path.stem + ".csv")
            tracks.parent.mkdir(exist_ok=True)
            source = track_batches(source, vehicle, fps, stride, tracks)
        with (out / (path.stem + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "frame",
                    "seconds",
                    "task",
                    "confidence",
                    "left",
                    "top",
                    "right",
                    "bottom",
                    "review",
                ]
            )
            for batch in source:
                samples += len(batch)
                for name, model in models.items():
                    results = model.predict(
                        [im for _, im in batch],
                        imgsz=640,
                        rect=False,
                        conf=thresholds[name],
                        verbose=False,
                    )
                    for (n, _), res in zip(batch, results, strict=True):
                        boxes = res.boxes.xyxy.tolist()
                        flags = trackers[name].update(boxes)
                        hits[name] += int(bool(boxes))
                        for box, s, flag in zip(boxes, res.boxes.conf.tolist(), flags):
                            w.writerow(
                                [
                                    n,
                                    round(n / fps, 3),
                                    name,
                                    round(s, 5),
                                    *box,
                                    int(flag),
                                ]
                            )
                            events[name] += int(flag)
        if not samples:
            raise ValueError(f"No frames in {path}")
        summary = dict(
            video=path.name,
            fps=fps,
            resolution=size,
            bytetrack=tracks is not None,
            seconds=round(cap.get(7) / fps, 3),
            samples=samples,
            hz=round(fps / stride, 3),
            confidence=thresholds,
            frames_with_boxes=hits,
            review=events,
        )
        summary["incidents"] = len(
            write_incidents(out / (path.stem + ".csv"), fps / stride, out, tracks)
        )
        if strict_motion:
            from vtia.domain.rider_impact import combine

            file = out / (path.stem + ".incidents.json")
            baseline = json.loads(file.read_text())
            (out / (path.stem + ".baseline.json")).write_text(
                json.dumps(baseline, indent=2)
            )
            if total <= 0:
                raise ValueError("Strict motion requires known frame count")
            riders, count = rider_pass(path, vehicle, fps, total)
            confirmed = combine(baseline, riders)
            file.write_text(json.dumps(confirmed, indent=2))
            summary.update(
                strict_motion=True,
                rider_samples=count,
                baseline_incidents=len(baseline),
                incidents=len(confirmed),
            )
        if plane is not None:
            from vtia.application.ground_metrics import export

            summary["ground"] = export(tracks, plane, fps, fps / stride, out / "ground")
        (out / (path.stem + ".json")).write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        cap.release()


def write_incidents(csv_path, hz, destination, tracks=None):
    """Replay saved detections, including rows without the legacy review flag."""
    from collections import defaultdict
    from dataclasses import asdict
    from vtia.domain.incident_confirmation import Confirmation, Signal

    frames_by_time = defaultdict(list)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["task"] not in CLASSES:
                raise ValueError(row["task"])
            box = tuple(float(row[k]) for k in ("left", "top", "right", "bottom"))
            frames_by_time[float(row["seconds"])].append(
                Signal(row["task"], float(row["confidence"]), box)
            )
    destination.mkdir(parents=True, exist_ok=True)
    motion_by_time = defaultdict(list)
    if tracks is not None:
        from vtia.domain.vehicle_motion import Kinematics, Motion

        kine = Kinematics(hz)
        metrics = destination / "motion" / csv_path.name
        metrics.parent.mkdir(exist_ok=True)
        with tracks.open(newline="") as raw, metrics.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(Motion.__annotations__))
            writer.writeheader()
            for row in csv.DictReader(raw):
                time = float(row["seconds"])
                box = tuple(float(row[k]) for k in ("left", "top", "right", "bottom"))
                sample = kine.add(int(row["id"]), row["vehicle"], time, box)
                if sample:
                    writer.writerow(asdict(sample))
                    if time in frames_by_time:
                        motion_by_time[time].append(sample)
    session = Confirmation(hz)
    for timestamp, signals in sorted(frames_by_time.items()):
        session.update(timestamp, signals, motion_by_time[timestamp])
    events = [asdict(e) for e in session.events]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / (csv_path.stem + ".incidents.json")
    target.write_text(json.dumps(events, indent=2), encoding="utf-8")
    return events
