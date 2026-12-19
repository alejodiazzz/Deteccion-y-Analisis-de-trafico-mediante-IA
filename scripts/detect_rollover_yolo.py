"""Independent, offline full-frame review of overturned vehicles."""

import argparse
import csv
import json
from pathlib import Path
import cv2
from vtia.domain.incident_persistence import Persistence as Persistence
from scripts.review_rollover_video import frames


def run(model, path, folder, cutoff):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps > 0:
        raise ValueError(path)
    tracker = Persistence()
    samples = events = 0
    with (folder / (path.stem + "_review.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "seconds",
                "confidence",
                "left",
                "top",
                "right",
                "bottom",
                "review",
            ]
        )
        for n, image in frames(path, max(1, round(fps / 8))):
            samples += 1
            result = model.predict(
                image, imgsz=320, rect=False, conf=cutoff, verbose=False, device="cpu"
            )[0]
            boxes = result.boxes.xyxy.tolist()
            flags = tracker.update(boxes)
            for box, score, flag in zip(boxes, result.boxes.conf.tolist(), flags):
                w.writerow([n, round(n / fps, 3), score, *box, int(flag)])
                events += int(flag)
    if not samples:
        raise ValueError("No decoded frames")
    print(path.name, samples, events, flush=True)


if __name__ == "__main__":
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    folder = args.weights.parent.parent
    cutoff = json.loads((folder / "evaluation.json").read_text())["cutoff"]
    model = YOLO(str(args.weights))
    for video in args.videos:
        run(model, video, folder, cutoff)
