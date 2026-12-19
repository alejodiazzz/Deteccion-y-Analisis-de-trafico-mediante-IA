"""Measure one-to-one localization, using validation to choose a confidence cutoff."""

import argparse
import csv
import json
from pathlib import Path
from scripts.build_rollover_yolo import DATA


def iou(a, b):
    if a is None or b is None:
        return 0.0
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )

    def area(x):
        return (x[2] - x[0]) * (x[3] - x[1])

    return overlap / (area(a) + area(b) - overlap) if overlap else 0.0


def measure(records, cutoff):
    tp = fp = fn = 0
    found = set()
    for record, boxes in records:
        accepted = [(score, ov) for score, ov in boxes if score >= cutoff]
        hit = int(any(ov >= 0.5 for score, ov in accepted))
        if hit:
            found.add(record["video"])
        tp += hit
        fp += len(accepted) - hit
        fn += int(record["positive"]) - hit
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        localized_videos=sorted(found),
    )


def infer(model, part, imgsz=320):
    with (DATA / "manifest.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == part]
    records = []
    for row in rows:
        name = row["file"]
        truth = (DATA / "labels" / part / (name + ".txt")).read_text().strip()
        target = None
        if truth:
            _, x, y, w, h = map(float, truth.split())
            target = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        result = model.predict(
            str(DATA / "images" / part / (name + ".jpg")),
            imgsz=imgsz,
            rect=False,
            device="cpu",
            conf=0.001,
            verbose=False,
        )[0]
        boxes = [
            (s, iou(box, target))
            for s, box in zip(result.boxes.conf.tolist(), result.boxes.xyxyn.tolist())
        ]
        records.append((row, boxes))
    return records


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    model = YOLO(str(args.weights))
    val = infer(model, "val")
    cutoff = max(
        [
            0.001,
            0.002,
            0.003,
            0.005,
            0.0075,
            0.01,
            0.025,
            0.05,
            0.1,
            0.15,
            0.2,
            0.25,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
        ],
        key=lambda c: (measure(val, c)["f1"], c),
    )
    test = infer(model, "test")
    result = dict(cutoff=cutoff, val=measure(val, cutoff), test=measure(test, cutoff))
    print(result)
    folder = args.weights.parent.parent
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
    with (folder / "localization.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["video", "frame", "split", "positive", "detections", "best_iou"]
        )
        for r, boxes in val + test:
            overlaps = [ov for s, ov in boxes if s >= cutoff]
            writer.writerow(
                [
                    r["video"],
                    r["frame"],
                    r["split"],
                    r["positive"],
                    len(overlaps),
                    max(overlaps, default=0.0),
                ]
            )


if __name__ == "__main__":
    main()
