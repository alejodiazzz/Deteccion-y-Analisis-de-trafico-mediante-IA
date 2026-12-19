"""Detect + track every video once and pickle the tracked detections, so rules can be replayed/tuned in seconds.

    python scripts/dump_tracks.py data/external/accidentes/extracted --split test --out outputs/tracks
Trusted local pickles written by this script only; never load pickles from elsewhere.
"""
import argparse
import hashlib
import pickle
import time
from pathlib import Path

from vtia.adapters.video_io import video_info
from vtia.compose import make_detector, make_tracker


def label_of(video: Path, root: Path) -> str:
    return "accident" if any(p.startswith("accident") for p in video.relative_to(root).parts[:-1]) else "normal"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--limit", type=int, help="per label, first N by name")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=Path("outputs/tracks"))
    a = ap.parse_args()
    videos = sorted(v for v in a.root.rglob("*.mp4") if a.split in v.relative_to(a.root).parts)
    if a.limit:
        videos = [v for lab in ("accident", "normal") for v in [x for x in videos if label_of(x, a.root) == lab][: a.limit]]
    out = a.out / a.split
    out.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(videos, 1):
        name = hashlib.sha1(str(v.relative_to(a.root)).encode("utf-8", "backslashreplace")).hexdigest()[:12] + ".pkl"
        if (out / name).exists():
            continue
        fps, _ = video_info(v)
        began = time.perf_counter()
        try:
            frames = [list(t) for t in make_tracker("bytetrack", a.model).track(make_detector(a.model, a.conf).detect(v), fps)]
        except Exception as e:
            print(f"[{i}/{len(videos)}] FAILED {e!r}", flush=True)
            continue
        with open(out / name, "wb") as fh:
            pickle.dump({"label": label_of(v, a.root), "fps": fps, "frames": frames, "video": v.name}, fh)
        print(f"[{i}/{len(videos)}] {label_of(v, a.root)} {len(frames)} frames {time.perf_counter() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
