"""Score a manually cropped vehicle. For research review only."""
import argparse
import cv2
import numpy as np
from scripts.rollover import OUT, encode


def predict(model, crops):
    with np.load(OUT / "posture.npz") as params:
        return (encode(model, crops) - params["center"]) @ params["weights"]


if __name__ == "__main__":
    from ultralytics import YOLO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", nargs="+")
    args = parser.parse_args()
    images = [cv2.imread(path) for path in args.crops]
    if any(im is None for im in images):
        parser.error("Unreadable crop")
    for path, score in zip(args.crops, predict(YOLO("yolo26n.pt"), images)):
        print(path, "possible_overturn" if score > 0 else "upright", round(score, 4))
