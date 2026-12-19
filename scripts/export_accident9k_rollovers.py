"""Export the visually reviewed subset. Do not infer posture from Accident labels."""

import csv
import shutil
import yaml
from scripts.import_accident9k import BASE
from scripts.build_rollover_yolo import DATA

REVIEWED = "00018 01441 01706 01808 02239 02274 04091 05050 05245 05503 05516 05521 05523 05698 05996 06016 06204 06224".split()


def main():
    out = BASE / "rollover"
    for kind in ("images", "labels"):
        (out / "train" / kind).mkdir(parents=True, exist_ok=True)
    with (BASE / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    with (out / "reviewed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sha256", "class", "original"])
        for number in REVIEWED:
            key = "train_" + number
            r = rows[key]
            if (
                r["duplicate_of"]
                or r["boxes"] != "1"
                or r["status"] != "ok"
                or r["hint"] != "1"
            ):
                raise ValueError(key)
            for folder, ext in [("images", ".jpg"), ("labels", ".txt")]:
                shutil.copyfile(
                    BASE / "train" / folder / (key + ext),
                    out / "train" / folder / ("a9k_" + key + ext),
                )
            w.writerow([key, r["sha256"], "overturned_vehicle", r["original"]])
    if (DATA / "data.yaml").is_file():
        cfg = yaml.safe_load((DATA / "data.yaml").read_text())
        cfg["train"] = [
            (DATA / "images/train").resolve().as_posix(),
            (out / "train/images").resolve().as_posix(),
        ]
        (out / "tad_plus_9k.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    main()
