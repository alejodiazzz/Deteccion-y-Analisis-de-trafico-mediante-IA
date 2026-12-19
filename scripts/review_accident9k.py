"""Render training-only hints with original accident boxes, never auto-assign posture."""

import csv
import cv2
import numpy as np
from scripts.import_accident9k import BASE


def main():
    with (BASE / "manifest.csv").open(encoding="utf-8-sig") as f:
        ids = sorted(
            r["id"]
            for r in csv.DictReader(f)
            if r["split"] == "train"
            and r["hint"] == "1"
            and r["status"] == "ok"
            and not r["duplicate_of"]
        )
    with (BASE / "candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "source_boxes"])
        for page, start in enumerate(range(0, len(ids), 25)):
            sheet = np.zeros((5 * 150, 5 * 192, 3), np.uint8)
            for i, key in enumerate(ids[start : start + 25]):
                image = cv2.resize(
                    cv2.imread(str(BASE / "train/images" / (key + ".jpg"))), (192, 130)
                )
                lines = (
                    (BASE / "train/labels" / (key + ".txt")).read_text().splitlines()
                )
                for line in lines:
                    _, x, y, w, h = map(float, line.split())
                    cv2.rectangle(
                        image,
                        (int((x - w / 2) * 192), int((y - h / 2) * 130)),
                        (int((x + w / 2) * 192), int((y + h / 2) * 130)),
                        (0, 255, 255),
                        1,
                    )
                a, b = divmod(i, 5)
                sheet[a * 150 : a * 150 + 130, b * 192 : (b + 1) * 192] = image
                cv2.putText(
                    sheet,
                    key,
                    (b * 192 + 5, a * 150 + 145),
                    0,
                    0.47,
                    (255, 255, 255),
                    1,
                )
                writer.writerow([key, len(lines)])
            cv2.imwrite(str(BASE / f"candidates_{page}.jpg"), sheet)
    print(len(ids))


if __name__ == "__main__":
    main()
