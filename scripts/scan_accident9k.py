"""Score all training boxes for review. No automatic changes to YOLO labels."""

import csv
from pathlib import Path
import numpy as np
import cv2
from scripts.import_accident9k import BASE
from scripts.rollover import encode

OUT = Path("outputs/accident9k")
TRAIN = BASE / "train"


def boxes(image, lines):
    h, w = image.shape[:2]
    for line in lines:
        _, x, y, a, b = map(float, line.split())
        yield (
            max(0, int((x - a / 2) * w)),
            max(0, int((y - b / 2) * h)),
            min(w, int(np.ceil((x + a / 2) * w))),
            min(h, int(np.ceil((y + b / 2) * h))),
        )


def run():
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    model = YOLO("yolo26n.pt")
    params = np.load("outputs/rollover/expanded/posture.npz")
    OUT.mkdir(exist_ok=True, parents=True)
    with (BASE / "rollover/reviewed.csv").open() as f:
        known = {r["id"] for r in csv.DictReader(f)}
    images = sorted((TRAIN / "images").glob("*.jpg"))
    with (OUT / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "box", "x1", "y1", "x2", "y2", "margin", "status"])
        for start in range(0, len(images), 32):
            crops, rows = [], []
            for p in images[start : start + 32]:
                image = cv2.imread(str(p))
                if image is None:
                    raise ValueError(p)
                lines = (
                    (TRAIN / "labels" / (p.stem + ".txt"))
                    .read_text()
                    .strip()
                    .splitlines()
                )
                regions = (
                    list(boxes(image, lines))
                    if lines
                    else [(0, 0, image.shape[1], image.shape[0])]
                )
                for j, (x, y, r, b) in enumerate(regions):
                    rows.append([p.stem, j if lines else -1, x, y, r, b])
                    crops.append(image[y:b, x:r])
            scores = (encode(model, crops) - params["center"]) @ params["weights"]
            for row, score in zip(rows, scores):
                status = (
                    "reviewed"
                    if row[0] in known
                    else "whole_frame"
                    if row[1] < 0
                    else "candidate"
                    if score > 0
                    else "low"
                )
                writer.writerow([*row, round(float(score), 7), status])
            f.flush()
            if start % 640 == 0:
                print(start, flush=True)
    print(len(images), flush=True)


if __name__ == "__main__":
    run()
