"""Create a portable Colab archive, with only human-reviewed supplemental labels."""

from pathlib import Path
import csv
import hashlib
from zipfile import ZipFile
from scripts.scan_accident9k import OUT, BASE, TRAIN
from scripts.build_rollover_yolo import DATA


def exclusions():
    with (OUT / "near_matches.csv").open() as f:
        return {r["exclude"] for r in csv.DictReader(f)}


def gallery():
    import cv2
    import numpy as np

    with (OUT / "scores.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: -float(r["margin"]))
    best = {}
    for r in rows:
        best.setdefault(r["id"], r)
    if len(best) != len(list((TRAIN / "images").glob("*.jpg"))):
        raise ValueError("Incomplete scan")
    with (OUT / "ranking.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(best.values())
    excluded = exclusions()
    eligible = [
        r
        for r in best.values()
        if r["status"] == "candidate"
        and r["id"] not in excluded
        and len(
            (TRAIN / "labels" / (r["id"] + ".txt")).read_text().strip().splitlines()
        )
        == 1
    ]
    for page in range(min(6, len(eligible) // 40)):
        sheet = np.zeros((8 * 105, 5 * 155, 3), np.uint8)
        for j, r in enumerate(eligible[page * 40 : page * 40 + 40]):
            img = cv2.resize(
                cv2.imread(str(TRAIN / "images" / (r["id"] + ".jpg"))), (155, 87)
            )
            _, x, y, w, h = map(
                float, (TRAIN / "labels" / (r["id"] + ".txt")).read_text().split()
            )
            cv2.rectangle(
                img,
                (int((x - w / 2) * 155), int((y - h / 2) * 87)),
                (int((x + w / 2) * 155), int((y + h / 2) * 87)),
                (0, 255, 255),
                1,
            )
            a, b = divmod(j, 5)
            sheet[a * 105 : a * 105 + 87, b * 155 : b * 155 + 155] = img
            cv2.putText(
                sheet,
                r["id"][-5:],
                (b * 155 + 5, a * 105 + 101),
                0,
                0.45,
                (255, 255, 255),
                1,
            )
        cv2.imwrite(str(OUT / f"review_{page}.jpg"), sheet)


def pack():
    path = OUT / "VTIA_Colab.zip"
    excluded = exclusions()
    with ZipFile(path, "w") as z:
        z.write(OUT / "near_matches.csv", "sources/near_matches.csv")
        z.write("yolo26n.pt")
        for name in [
            "source_README.md",
            "source_annotation_guidelines.pdf",
            "manifest.csv",
        ]:
            z.write(BASE / name, "sources/" + name)
        z.write(DATA / "manifest.csv", "sources/tad.csv")
        z.write(OUT / "ranking.csv", "sources/ranking.csv")
        for part in ("train", "valid", "test"):
            for image in sorted((BASE / part / "images").glob("*.jpg")):
                if image.stem in excluded:
                    continue
                z.write(image, f"accident/images/{part}/{image.name}")
                z.write(
                    BASE / part / "labels" / (image.stem + ".txt"),
                    f"accident/labels/{part}/{image.stem}.txt",
                )
        for image in sorted((DATA / "images").glob("*/*.jpg")):
            part = image.parent.name
            z.write(image, f"rollover/images/{part}/{image.name}")
            z.write(
                DATA / "labels" / part / (image.stem + ".txt"),
                f"rollover/labels/{part}/{image.stem}.txt",
            )
        with (BASE / "rollover/reviewed.csv").open() as f:
            ids = {r["id"] for r in csv.DictReader(f)}
        extra = Path("configs/accident9k_reviewed.txt")
        if extra.exists():
            ids.update(extra.read_text(encoding="utf-8-sig").split())
        ids -= excluded
        for key in sorted(ids):
            if not key.startswith("train_") or not key[6:].isdigit():
                raise ValueError(key)
            label = TRAIN / "labels" / (key + ".txt")
            if len(label.read_text().split()) != 5:
                raise ValueError(label)
            z.write(
                TRAIN / "images" / (key + ".jpg"),
                f"rollover/images/train/a9k_{key}.jpg",
            )
            z.write(label, f"rollover/labels/train/a9k_{key}.txt")
        z.writestr("sources/approved.txt", "\n".join(sorted(ids)))
    with ZipFile(path) as z:
        if z.testzip() or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Archive integrity failed")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    path.with_suffix(".sha256").write_text(digest)
    print(len(ids), path.stat().st_size, digest)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["gallery", "pack"])
    args = ap.parse_args()
    gallery() if args.action == "gallery" else pack()
