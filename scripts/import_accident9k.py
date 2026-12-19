"""Import nested AccidentDetection-9k into a fresh directory using short local IDs."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

BASE = Path("data/external/accident9k")
HINT = re.compile(
    r"roll[-_ ]?over|overturn|flipp?ed|upside[-_ ]?down|volcad|vuelco|capotag|turned[-_ ]?turtle|on[-_ ]?(its[-_ ]?)?side|overturned|palti",
    re.I,
)


def validate(raw):
    rows = []
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if not (cls == 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError("invalid YOLO row")
        if min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -0.001:
            raise ValueError("out of bounds")
        rows.append(line)
    return len(rows)


def import_zip(source, base):
    base.mkdir(parents=True, exist_ok=False)
    nested = base / "source.zip"
    with ZipFile(source) as outer:
        for path in outer.namelist():
            name = PurePosixPath(path).name
            if name in ("README.md", "annotation_guidelines.pdf", "data.yaml"):
                (base / ("source_" + name)).write_bytes(outer.read(path))
            if name == "Accident_Detection.zip":
                with outer.open(path) as src, nested.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
    counts = Counter()
    seen = {}
    with (
        ZipFile(nested) as z,
        (base / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "split",
                "original",
                "sha256",
                "boxes",
                "status",
                "duplicate_of",
                "hint",
            ]
        )
        names = set(z.namelist())
        for part in ("test", "valid", "train"):
            for kind in ("images", "labels"):
                (base / part / kind).mkdir(parents=True)
            prefix = f"Accident_Detection/Dataset/{part}/images/"
            files = sorted(
                n for n in names if n.startswith(prefix) and n.lower().endswith(".jpg")
            )
            if not files:
                raise ValueError(part)
            for i, name in enumerate(files):
                key = f"{part}_{i:05d}"
                label = name.replace("/images/", "/labels/")[:-4] + ".txt"
                image = z.read(name)
                digest = hashlib.sha256(image).hexdigest()
                raw = z.read(label) if label in names else None
                status = "ok"
                boxes = 0
                try:
                    if raw is None:
                        raise ValueError("missing label")
                    boxes = validate(raw)
                    if (
                        cv2.imdecode(
                            np.frombuffer(image, np.uint8), cv2.IMREAD_REDUCED_COLOR_4
                        )
                        is None
                    ):
                        raise ValueError("bad jpeg")
                except (ValueError, cv2.error) as exc:
                    status = str(exc)
                repeat = seen.get(digest, "")
                hint = int(bool(HINT.search(PurePosixPath(name).name)))
                if status == "ok" and not repeat:
                    seen[digest] = key
                    (base / part / "images" / (key + ".jpg")).write_bytes(image)
                    (base / part / "labels" / (key + ".txt")).write_bytes(raw)
                    counts[part] += 1
                    counts["boxes"] += boxes
                    counts["empty"] += int(boxes == 0)
                    counts["train_hints"] += int(part == "train" and hint)
                else:
                    counts["duplicate" if repeat else "invalid"] += 1
                writer.writerow([key, part, name, digest, boxes, status, repeat, hint])
            print(part, dict(counts), flush=True)
    cfg = dict(
        path=base.resolve().as_posix(),
        train="train/images",
        val="valid/images",
        test="test/images",
        names={0: "Accident"},
    )
    (base / "data.yaml").write_text(yaml.safe_dump(cfg))
    (base / "summary.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    import_zip(args.source, args.out)
