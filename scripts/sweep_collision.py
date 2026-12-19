"""Replay the collision heuristic over pickled tracks (scripts/dump_tracks.py) for a grid of thresholds.

    python scripts/sweep_collision.py outputs/tracks/train                # table of configs, video-level hit rates
    python scripts/sweep_collision.py outputs/tracks/test --one 1.0,0.15,1.5,0.25,1.0   # footprint,overlap,speed,decel,contact_s
Tune on train, then report ONE config on test. Pickles are trusted local files written by dump_tracks.py.
"""
import argparse
import csv
import itertools
import pickle
from pathlib import Path

import vtia.domain.collision as col
from vtia.domain.collision import CollisionMonitor
from vtia.domain.models import Collision


def load(folder: Path) -> list[dict]:
    return [pickle.load(open(p, "rb")) for p in sorted(folder.glob("*.pkl"))]


def hit(video: dict, footprint: float, params: Collision) -> float | None:
    col.FOOTPRINT = footprint
    monitor = CollisionMonitor(params, video["fps"])
    for f, tracked in enumerate(video["frames"]):
        if monitor.update(f, tracked):
            return f / video["fps"]
    return None


def rates(videos: list[dict], footprint: float, params: Collision):
    out = {}
    for lab in ("accident", "normal"):
        sel = [v for v in videos if v["label"] == lab]
        out[lab] = (sum(hit(v, footprint, params) is not None for v in sel), len(sel))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--one", help="footprint,min_overlap,min_speed,decel_frac,contact_s")
    ap.add_argument("--review", type=Path, help="CSV of first alerts and misses for --one")
    a = ap.parse_args()
    if a.review and not a.one:
        ap.error("--review requires --one")
    videos = load(a.folder)
    print(f"{len(videos)} videos: {sum(v['label'] == 'accident' for v in videos)} accident, "
          f"{sum(v['label'] == 'normal' for v in videos)} normal")
    if a.one:
        fp, ov, sp, dc, ct = (float(x) for x in a.one.split(","))
        configs = [(fp, Collision(ov, sp, dc, ct))]
    else:
        configs = [(fp, Collision(ov, sp, dc, ct)) for fp, ov, sp, dc, ct in itertools.product(
            (0.35, 1.0), (0.05, 0.15), (0.5, 1.0, 1.5), (0.25, 0.5), (0.4, 0.7, 1.0))]
    print("footprint overlap speed decel contact | accident hit | normal hit")
    for fp, p in configs:
        if a.review:
            with a.review.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["video", "label", "first_alert_s", "duration_s"])
                for video in videos:
                    first = hit(video, fp, p)
                    writer.writerow([video["video"], video["label"],
                                     round(first, 3) if first is not None else "",
                                     round(len(video["frames"]) / video["fps"], 3)])
        r = rates(videos, fp, p)
        print(f"{fp:>9} {p.min_overlap:>7} {p.min_speed:>5} {p.decel_frac:>5} {p.contact_s:>7} | "
              f"{r['accident'][0]:>3}/{r['accident'][1]:<3} | {r['normal'][0]:>3}/{r['normal'][1]}", flush=True)


if __name__ == "__main__":
    main()
