"""Package only the TAD training frames visually reviewed in experiment E10."""

import csv
from pathlib import Path
import shutil


REVIEWED = {10: 399, 16: 249, 18: 396, 38: 399, 46: 392, 48: 270}


def main():
    folder = Path("outputs/traffic_negatives")
    out = folder / "reviewed"
    with (folder / "candidates.csv").open() as f:
        for row in csv.DictReader(f):
            source = Path(row["source"])
            allowed = {f"20220518_acci-bg{n}": frame for n, frame in REVIEWED.items()}
            if (
                source.parent
                != Path("data/external/accidentes/extracted/TAD-benchmark/train/normal")
                or allowed.get(source.stem) != int(row["frame"])
                or row["image"] != source.stem + ".jpg"
            ):
                continue
            for sub in ["images", "labels"]:
                (out / sub / "train").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / row["image"], out / "images/train" / row["image"])
            label = out / "labels/train" / (source.stem + ".txt")
            label.touch(exist_ok=True)


if __name__ == "__main__":
    main()
