"""Sample independent control vehicles from local TAD train/normal tracks."""

import csv
import cv2
import numpy as np
from scripts.train_rollover import FOLDER
from scripts.sweep_collision import load
from scripts.rollover import ROOT, OUT


def main():
    controls = []
    with (FOLDER / "controls.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "frame", "x", "y", "r", "b", "file"])
        for video in load(OUT.parent / "tracks" / "train"):
            if video["label"] != "normal":
                continue
            best = {}
            for i, dets in enumerate(video["frames"]):
                for d in dets:
                    if (
                        d.track_id is None
                        or d.confidence < 0.6
                        or d.road_class not in ("car", "truck", "bus")
                    ):
                        continue
                    x, y, r, b = (max(0, int(v)) for v in d.box)
                    size = min(r - x, b - y)
                    if size > max(32, best.get(d.track_id, (0,))[0]):
                        best[d.track_id] = (size, i, x, y, r, b)
            cap = cv2.VideoCapture(str(ROOT / "normal" / video["video"]))
            for _, i, x, y, r, b in sorted(best.values(), reverse=True)[:4]:
                cap.set(1, i)
                ok, im = cap.read()
                if not ok:
                    continue
                crop = im[y:b, x:r]
                name = f"control_{len(controls)}.jpg"
                cv2.imwrite(str(FOLDER / name), crop)
                writer.writerow([video["video"], i, x, y, r, b, name])
                controls.append(cv2.resize(crop, (80, 50)))
            cap.release()
    print(len(controls))
    while len(controls) % 10:
        controls.append(np.zeros_like(controls[0]))
    cv2.imwrite(
        str(FOLDER / "controls.jpg"),
        np.vstack(
            [np.hstack(controls[i : i + 10]) for i in range(0, len(controls), 10)]
        ),
    )


if __name__ == "__main__":
    main()
