"""Recompute optical flow and event flags on cached boxes and margins."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
import cv2
from scripts.review_rollover_video import frames
from scripts.train_rollover import FOLDER
from scripts.rollover import ROOT
from vtia.domain.roll_review import RollReview, image_rotation


def replay(path):
    (source,) = ROOT.rglob(path.stem.removesuffix("_tracks") + ".mp4")
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(5)
    cap.release()
    by_frame = defaultdict(list)
    with path.open() as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        for row in reader:
            by_frame[int(row["frame"])].append(row)
    stride = max(1, round(fps / 8))
    previous, last, monitors = None, {}, {}
    events = []
    with (FOLDER / path.name.replace("_tracks", "_replay")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for frame, im in frames(source, stride):
            gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 1)
            boxes = {}
            for row in by_frame.pop(frame, []):
                track = row["track"]
                box = tuple(int(row[k]) for k in ("left", "top", "right", "bottom"))
                angle = (
                    image_rotation(previous, gray, last[track], smoothed=True)
                    if track in last
                    else None
                )
                event = monitors.setdefault(track, RollReview()).update(
                    frame / fps, float(row["margin"]), angle
                )
                row.update(angle=angle, event=event)
                writer.writerow(row)
                boxes[track] = box
                if event:
                    events.append(event)
            previous, last = gray, boxes
    if by_frame:
        raise ValueError("Run the original video review at 8 Hz")
    print(source.name, len(events), events.count("possible_roll_motion"), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        replay(Path(name))
