"""Fit a posture classifier on reviewed crops, balancing the seed observations."""

import csv
import cv2
import numpy as np
from scripts.rollover import OUT, encode

FOLDER = OUT / "expanded"


def balanced_fit(x, y):
    # Equal total weight for each posture despite the extra traffic controls.
    scales = np.sqrt([len(y) / (2 * np.count_nonzero(y == label)) for label in y])
    center = np.average(x, axis=0, weights=scales**2)
    z = (x - center) * scales[:, None]
    weights = z.T @ np.linalg.solve(z @ z.T + 0.1 * np.eye(len(z)), y * scales)
    return center, weights


def train():
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    with (FOLDER / "reviewed.csv").open() as f:
        rows = list(csv.DictReader(f))
    vectors = []
    for i in range(0, len(rows), 16):
        crops = [cv2.imread(str(FOLDER / r["file"])) for r in rows[i : i + 16]]
        vectors.extend(encode(model, crops))
    seeds = sorted(set(int(r["seed"]) for r in rows))
    entries, x = [], []
    for seed in seeds:
        indexes = [i for i, r in enumerate(rows) if int(r["seed"]) == seed]
        entries.append(rows[indexes[0]])
        x.append(np.mean([vectors[i] for i in indexes], axis=0))
    x = np.stack(x)
    for video in {r["video"] for r in rows}:
        if len({r["fold"] for r in rows if r["video"] == video}) != 1:
            raise ValueError("Split across folds: " + video)
    with (FOLDER / "controls.csv").open() as f:
        controls = list(csv.DictReader(f))
    names = sorted({r["video"] for r in controls})
    for r in controls:
        r.update(state="upright", fold="control_" + str(names.index(r["video"]) % 5))
    if set(names) & {r["video"] for r in entries}:
        raise ValueError("Overlapping controls")
    entries.extend(controls)
    for i in range(0, len(controls), 16):
        crops = [cv2.imread(str(FOLDER / r["file"])) for r in controls[i : i + 16]]
        x = np.vstack((x, encode(model, crops)))
    y = np.array([-1 if r["state"] == "upright" else 1 for r in entries])
    groups = np.array([r["fold"] for r in entries])
    scores = np.zeros(len(entries))
    for group in np.unique(groups):
        hold = groups == group
        center, weights = balanced_fit(x[~hold], y[~hold])
        scores[hold] = (x[hold] - center) @ weights
    with (FOLDER / "validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "state", "fold", "score"])
        for r, s in zip(entries, scores):
            w.writerow([r["video"], r["state"], r["fold"], s])
    for group in [*np.unique(groups), None]:
        mask = groups != group if group else np.ones(len(y), dtype=bool)
        center, weights = balanced_fit(x[mask], y[mask])
        np.savez(
            FOLDER / (f"without_{group}.npz" if group else "posture.npz"),
            center=center,
            weights=weights,
        )
    print("TP FP", sum((scores > 0) & (y == 1)), sum((scores > 0) & (y == -1)))


if __name__ == "__main__":
    train()
