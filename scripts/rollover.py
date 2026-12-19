"""Offline vehicle posture baseline. Coordinates refer to a 190 x 120 preview."""
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/external/accidentes/extracted/TAD-benchmark/train")
OUT = Path("outputs/rollover")


def extract(row):
    path, = ROOT.rglob(row["video"])
    cap = cv2.VideoCapture(str(path))
    try:
        frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * float(row["fraction"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise ValueError(path)
    finally:
        cap.release()
    h, w = image.shape[:2]
    x, y, r, b = [round(int(row[k])*scale) for k, scale in
                  zip(("x1", "y1", "x2", "y2"), (w/190, h/120, w/190, h/120))]
    return image[y:b, x:r]


def encode(model, crops):
    # Same input geometry for all crops, including single-image inference.
    images = [cv2.resize(crop, (224, 224)) for crop in crops]
    vectors = model.embed(images, imgsz=224, embed=[9, 22], device="cpu", verbose=False)
    x = np.stack([v.cpu().numpy() for v in vectors]).astype(float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def fit(x, y):
    center = x.mean(axis=0)
    z = x - center
    weights = z.T @ np.linalg.solve(z @ z.T + .1*np.eye(len(z)), y)
    return center, weights


def evaluate(x, y, groups):
    scores = np.zeros(len(y))
    for group in np.unique(groups):
        hold = groups == group
        center, weights = fit(x[~hold], y[~hold])
        scores[hold] = (x[hold] - center) @ weights
    return scores


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    with open("configs/rollover.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    crops = [extract(row) for row in rows]
    cv2.imwrite(str(OUT / "audit.jpg"), np.vstack([
        np.hstack([cv2.resize(c, (170, 85)) for c in crops[i:i+2]])
        for i in range(0, len(crops), 2)]))
    groups = np.array([r["fold"] for r in rows])
    y = np.array([-1 if r["state"] == "upright" else 1 for r in rows])
    x = encode(YOLO("yolo26n.pt"), crops)
    scores = evaluate(x, y, groups)
    with (OUT / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "state", "fold", "score", "predicted_overturned"])
        for row, score in zip(rows, scores):
            writer.writerow([row["video"], row["state"], row["fold"], score, int(score > 0)])
    center, weights = fit(x, y)
    np.savez(OUT / "posture.npz", center=center, weights=weights)
    print("TP FP", sum((scores > 0) & (y == 1)), sum((scores > 0) & (y == -1)))


if __name__ == "__main__":
    main()
