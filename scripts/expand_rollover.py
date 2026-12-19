"""Propagate TAD seed annotations locally. Review the montage before accepting rows."""

import csv
import cv2
import numpy as np
from scripts.rollover import ROOT, OUT


def propagate(row, radius=6):
    (path,) = ROOT.rglob(row["video"])
    cap = cv2.VideoCapture(str(path))
    try:
        anchor = int(cap.get(7) * float(row["fraction"]))
        start = max(0, anchor - radius)
        cap.set(1, start)
        frames = {}
        for i in range(start, anchor + radius + 1):
            ok, image = cap.read()
            if not ok:
                break
            frames[i] = cv2.resize(image, (570, 360))
    finally:
        cap.release()
    x, y, r, b = [3 * int(row[k]) for k in ("x1", "y1", "x2", "y2")]
    template = frames[anchor][y:b, x:r]
    for i, image in frames.items():
        a, c = max(0, x - 65), max(0, y - 45)
        area = image[c : b + 45, a : r + 65]
        _, score, _, (u, v) = cv2.minMaxLoc(
            cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        )
        u += a
        v += c
        if score >= 0.68:
            yield (
                i - anchor,
                i,
                (u, v, u + r - x, v + b - y),
                score,
                image[v : v + b - y, u : u + r - x],
            )


def main():
    folder = OUT / "expanded"
    folder.mkdir(exist_ok=True, parents=True)
    with open("configs/rollover.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    audit = np.zeros((len(rows) * 42, 13 * 74, 3), np.uint8)
    with (folder / "candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "video",
                "frame",
                "left",
                "top",
                "right",
                "bottom",
                "similarity",
                "state",
                "fold",
                "file",
            ]
        )
        for j, row in enumerate(rows):
            for offset, frame, box, score, crop in propagate(row):
                name = f"{j}_{frame}.jpg"
                if not cv2.imwrite(str(folder / name), crop):
                    raise OSError(name)
                writer.writerow(
                    [
                        j,
                        row["video"],
                        frame,
                        *box,
                        round(score, 4),
                        row["state"],
                        row["fold"],
                        name,
                    ]
                )
                k = (offset + 6) * 74
                audit[j * 42 : j * 42 + 42, k : k + 74] = cv2.resize(crop, (74, 42))
    cv2.imwrite(str(folder / "review.jpg"), audit)


if __name__ == "__main__":
    main()
