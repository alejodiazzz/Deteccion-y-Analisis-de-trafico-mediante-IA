"""Run the collision heuristic over a folder tree of videos labelled by folder name (TAD layout).

A video's label is `accident` if any folder above it starts with "accident", else `normal`. TAD only labels
whole videos, not the instant of the crash, so this measures video-level hits and false alarms, and when the
first alert fired. It cannot say whether an alert was at the right moment.

    python scripts/eval_collision.py data/external/accidentes/extracted --split test --out outputs/collision_eval
Resumable: videos already in results.csv are skipped.
"""
import argparse
import csv
import time
from pathlib import Path

from vtia.application.process_video import process_video
from vtia.adapters.video_io import video_info
from vtia.compose import make_detector, make_tracker
from vtia.domain.models import Collision, Line, PointConfig


def label_of(video: Path, root: Path) -> str:
    return "accident" if any(p.startswith("accident") for p in video.relative_to(root).parts[:-1]) else "normal"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--limit", type=int, help="process at most N videos per label (first N by name)")
    ap.add_argument("--out", type=Path, default=Path("outputs/collision_eval"))
    a = ap.parse_args()

    videos = sorted(v for v in a.root.rglob("*.mp4") if a.split == "all" or f"{a.split}" in v.relative_to(a.root).parts)
    if a.limit:
        keep = []
        for lab in ("accident", "normal"):
            keep += [v for v in videos if label_of(v, a.root) == lab][: a.limit]
        videos = keep
    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / "results.csv"
    done = set()
    if csv_path.exists():
        done = {r["video"] for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
    fields = ["video", "label", "frames", "fps", "alerts", "first_alert_s", "seconds"]
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for i, v in enumerate(videos, 1):
            rel = "/".join(v.relative_to(a.root).parts[-3:]).encode("ascii", "replace").decode()
            key = str(v.relative_to(a.root)).encode("ascii", "backslashreplace").decode()
            if key in done:
                continue
            fps, _ = video_info(v)
            point = PointConfig((Line("l", (0, 0), (1, 1), "a", "b"),), collision=Collision())
            began = time.perf_counter()
            try:
                res = process_video(v, make_detector(a.model, a.conf), make_tracker("bytetrack", a.model), point, fps)
            except Exception as e:  # a corrupt video must not stop a 400-video run
                print(f"[{i}/{len(videos)}] {rel}: FAILED {e!r}", flush=True)
                continue
            hits = [x for x in res.alerts if x.kind == "collision"]
            w.writerow({"video": key, "label": label_of(v, a.root), "frames": res.frames, "fps": fps,
                        "alerts": len(hits), "first_alert_s": round(hits[0].frame / fps, 2) if hits else "",
                        "seconds": round(time.perf_counter() - began, 1)})
            fh.flush()
            print(f"[{i}/{len(videos)}] {rel}: {len(hits)} alerts", flush=True)


if __name__ == "__main__":
    main()
