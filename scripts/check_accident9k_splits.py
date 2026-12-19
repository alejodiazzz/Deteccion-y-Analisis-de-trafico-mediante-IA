"""Find near matches across splits for exclusion from the Colab copy."""

import csv
import cv2
import numpy as np
from scripts.scan_accident9k import BASE, OUT


def fingerprint(p):
    small = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    resized = cv2.resize(small, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(resized.astype(np.float32))[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def main():
    previous = {}
    with (OUT / "near_matches.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exclude", "keep", "distance"])
        for split in ("test", "valid", "train"):
            current = {}
            for p in sorted((BASE / split / "images").glob("*.jpg")):
                h = fingerprint(p)
                best = min(
                    (((h ^ v).bit_count(), k) for k, v in previous.items()),
                    default=(64, ""),
                )
                if best[0] <= 4:
                    w.writerow([p.stem, best[1], best[0]])
                else:
                    current[p.stem] = h
            previous.update(current)
            print(split, len(current), flush=True)


if __name__ == "__main__":
    main()
