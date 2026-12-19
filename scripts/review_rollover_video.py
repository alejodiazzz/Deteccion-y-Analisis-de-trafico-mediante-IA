"""Run offline automatic posture review on videos, without publishing alerts."""

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from scripts.train_rollover import FOLDER
from scripts.rollover import encode
from vtia.domain.roll_review import RollReview, image_rotation


def model_for(path):
    with (FOLDER / "reviewed.csv").open() as f:
        folds = {r["fold"] for r in csv.DictReader(f) if r["video"] == path.name}
    with (FOLDER / "controls.csv").open() as f:
        names = sorted({r["video"] for r in csv.DictReader(f)})
    if path.name in names:
        folds.add("control_" + str(names.index(path.name) % 5))
    if len(folds) > 1:
        raise ValueError("Ambiguous fold")
    return FOLDER / (f"without_{folds.pop()}.npz" if folds else "posture.npz")


def frames(path, stride):
    cap = cv2.VideoCapture(str(path))
    try:
        n = 0
        while cap.grab():
            if n % stride == 0:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Undecodable frame {n}")
                yield n, image
            n += 1
    finally:
        cap.release()


def run(path, detector, encoder, hz):
    from vtia.adapters.mot_tracker import MotTracker
    from vtia.domain.classes import RoadClass
    from vtia.domain.models import Detection

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(5)
    cap.release()
    if not fps > 0:
        raise ValueError(path)
    stride = max(1, round(fps / hz))
    params = model_for(path)
    with np.load(params) as p:
        center, weights = p["center"], p["weights"]
    current = {}

    def detections():
        for n, image in frames(path, stride):
            current.update(image=image, n=n)
            boxes = detector.predict(
                image, classes=[2, 5, 7], imgsz=640, conf=0.12, verbose=False
            )[0].boxes
            yield [
                Detection(n, RoadClass(detector.names[int(c)]), float(s), tuple(box))
                for box, s, c in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                )
            ]

    previous = None
    last, monitors = {}, {}
    count = events = processed = 0
    dest = FOLDER / (path.stem + "_tracks.csv")
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "time",
                "track",
                "left",
                "top",
                "right",
                "bottom",
                "margin",
                "angle",
                "event",
            ]
        )
        for tracks in MotTracker(track_thresh=0.25).track(detections(), fps / stride):
            processed += 1
            image, n = current["image"], current["n"]
            gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1)
            h, width = gray.shape
            boxes, crops = {}, []
            for d in tracks:
                x, y, r, b = (max(0, int(v)) for v in d.box)
                r, b = min(width, r), min(h, b)
                if min(r - x, b - y) < 32 or d.track_id in boxes:
                    continue
                boxes[d.track_id] = (x, y, r, b)
                crops.append(image[y:b, x:r])
            if crops:
                margins = (encode(encoder, crops) - center) @ weights
                for (track, box), margin in zip(boxes.items(), margins):
                    angle = (
                        image_rotation(previous, gray, last[track], smoothed=True)
                        if track in last
                        else None
                    )
                    event = monitors.setdefault(track, RollReview()).update(
                        n / fps, margin, angle
                    )
                    w.writerow(
                        [n, round(n / fps, 3), track, *box, margin, angle, event]
                    )
                    count += 1
                    events += int(bool(event))
            previous, last = gray, boxes
    if not processed:
        raise ValueError("No frames decoded")
    print(path.name, params.name, processed, count, events, flush=True)


if __name__ == "__main__":
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--hz", type=float, default=8)
    args = ap.parse_args()
    if args.hz < 3:
        ap.error("Use at least 3 Hz")
    detector, encoder = YOLO("yolo26n.pt"), YOLO("yolo26n.pt")
    for path in args.videos:
        run(path, detector, encoder, args.hz)
