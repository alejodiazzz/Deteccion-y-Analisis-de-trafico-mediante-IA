"""Build full-frame, one-class TAD dataset. Only annotated overturned vehicles count."""

from collections import defaultdict
import csv
from pathlib import Path
import cv2
import yaml
from scripts.rollover import ROOT
from scripts.train_rollover import FOLDER

BASE = Path("outputs/rollover/yolo")
DATA = BASE / "dataset"


def split(fold):
    return "test" if fold in (3, 6, 10) else "val" if fold in (1, 9) else "train"


def label(row):
    x, y, r, b = [int(row[k]) for k in ("left", "top", "right", "bottom")]
    if not (0 <= x < r <= 570 and 0 <= y < b <= 360):
        raise ValueError(row)
    return f"0 {(x + r) / 1140:.7f} {(y + b) / 720:.7f} {(r - x) / 570:.7f} {(b - y) / 360:.7f}"


def samples():
    grouped = defaultdict(list)
    with (FOLDER / "reviewed.csv").open() as f:
        for row in csv.DictReader(f):
            if row["state"] in ("inverted", "side"):
                grouped[row["video"]].append(row)
    for name, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: int(r["frame"]))
        part = split(int(rows[0]["fold"]))
        for row in rows[::2]:
            yield name, int(row["frame"]), part, label(row)
    normal = defaultdict(list)
    with (FOLDER / "controls.csv").open() as f:
        for row in csv.DictReader(f):
            normal[row["video"]].append(int(row["frame"]))
    for i, name in enumerate(sorted(normal)):
        part = ("test", "val", "train", "train", "train", "train")[i % 6]
        if name in grouped:
            raise ValueError(name)
        for frame in sorted(set(normal[name]))[:2]:
            yield name, frame, part, ""


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    planned = list(samples())
    expected = {
        (part, f"{Path(name).stem}_f{frame}") for name, frame, part, _ in planned
    }
    if len(expected) != len(planned):
        raise ValueError("Duplicate frame keys")
    for kind in ("images", "labels"):
        if any(
            (p.parent.name, p.stem) not in expected for p in (DATA / kind).glob("*/*")
        ):
            raise ValueError(
                "Unexpected files in existing split. Use a fresh dataset folder."
            )
    paths = {}
    counts = defaultdict(int)
    with (DATA / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "frame", "split", "positive", "file"])
        for name, frame, part, target in planned:
            if paths.setdefault(name, part) != part:
                raise ValueError("Video split across sets")
            (path,) = ROOT.rglob(name)
            cap = cv2.VideoCapture(str(path))
            try:
                cap.set(1, frame)
                ok, image = cap.read()
                if not ok:
                    raise ValueError((name, frame))
            finally:
                cap.release()
            stem = f"{path.stem}_f{frame}"
            for kind in ("images", "labels"):
                (DATA / kind / part).mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(DATA / "images" / part / (stem + ".jpg")), image):
                raise OSError(stem)
            (DATA / "labels" / part / (stem + ".txt")).write_text(target)
            writer.writerow([name, frame, part, int(bool(target)), stem])
            counts[part, bool(target)] += 1
    cfg = dict(path=DATA.resolve().as_posix(), names={0: "overturned_vehicle"})
    for part in ("train", "val", "test"):
        cfg[part] = "images/" + part
    (DATA / "data.yaml").write_text(yaml.safe_dump(cfg))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    build()
