"""Vehicle tracks aligned with the same sampled frames as both scene models."""

import csv
from pathlib import Path
from vtia.domain.models import Detection
from vtia.domain.classes import RoadClass


def vehicle_model(weights):
    from ultralytics import YOLO

    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    return YOLO(str(weights))


def track_batches(source, model, fps, stride, destination):
    """Run one ByteTrack session per video. Forward decoded batches unchanged."""
    from vtia.adapters.mot_tracker import MotTracker

    current = {}

    def detections():
        for batch in source:
            current["batch"] = batch
            results = model.predict(
                [im for _, im in batch],
                classes=[2, 3, 5, 7],
                conf=0.1,
                imgsz=640,
                rect=False,
                verbose=False,
            )
            for i, ((n, _), result) in enumerate(zip(batch, results, strict=True)):
                current["index"] = i
                boxes = result.boxes
                yield [
                    Detection(n, RoadClass(model.names[int(c)]), float(s), tuple(box))
                    for box, s, c in zip(
                        boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                    )
                ]

    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame",
                "seconds",
                "id",
                "vehicle",
                "confidence",
                "left",
                "top",
                "right",
                "bottom",
            ]
        )
        for tracks in MotTracker("bytetrack", track_thresh=0.25).track(
            detections(), fps / stride
        ):
            for d in tracks:
                writer.writerow(
                    [
                        d.frame,
                        round(d.frame / fps, 3),
                        d.track_id,
                        d.road_class.value,
                        round(d.confidence, 5),
                        *d.box,
                    ]
                )
            if current["index"] == len(current["batch"]) - 1:
                yield current["batch"]
