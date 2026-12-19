"""Recompute only the vehicle tracks for previously reviewed files."""

from pathlib import Path
import json
import cv2
from vtia.application.incident_review import batches
from vtia.application.incident_tracks import track_batches, vehicle_model

OUT = Path("outputs/motion_review")


def reports():
    for folder in (
        "outputs/incident_review/validation",
        "outputs/confirmation/independent",
    ):
        yield from sorted(Path(folder).glob("*.csv"))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    model = vehicle_model("yolo26n.pt")
    sources = {
        p.stem: p
        for p in Path("data/external/accidentes/extracted/TAD-benchmark").rglob("*.mp4")
    }
    sources["vehicles"] = Path("data/samples/vehicles.mp4")
    for report in reports():
        meta = json.loads(report.with_suffix(".json").read_text())
        path = sources[report.stem]
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(5)
            stride = max(1, round(fps / meta["hz"]))
            target = OUT / (path.stem + ".tracks.csv")
            n = sum(
                len(batch)
                for batch in track_batches(
                    batches(cap, stride), model, fps, stride, target
                )
            )
            if n != meta["samples"]:
                raise ValueError(path)
            print(path.stem, n, flush=True)
        finally:
            cap.release()


def compare():
    from vtia.application.incident_review import write_incidents
    import csv

    with (OUT / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["video", "marks", "visual", "with_motion", "linked", "motion_confirmed"]
        )
        for report in reports():
            meta = json.loads(report.with_suffix(".json").read_text())
            baseline = write_incidents(report, meta["hz"], OUT / "visual")
            events = write_incidents(
                report, meta["hz"], OUT, OUT / (report.stem + ".tracks.csv")
            )
            w.writerow(
                [
                    report.stem,
                    sum(meta["review"].values()),
                    len(baseline),
                    len(events),
                    sum(e["motion"] is not None for e in events),
                    sum(e["evidence"].endswith("_stop") for e in events),
                ]
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true")
    if not parser.parse_args().cached:
        main()
    compare()
