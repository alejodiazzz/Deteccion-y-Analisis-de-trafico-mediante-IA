"""Mine normal train clips for manual review before adding empty YOLO labels."""

from pathlib import Path
import csv
import cv2
from ultralytics import YOLO


def main():
    folder = Path("data/external/accidentes/extracted/TAD-benchmark/train/normal")
    out = Path("outputs/traffic_negatives")
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO("outputs/colab/ensayo_01/accident/weights/best.pt")
    videos = sorted(folder.glob("*.mp4"))[:24]
    if not videos:
        raise FileNotFoundError(folder)
    with (out / "candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "source", "frame", "confidence"])
        for path in videos:
            cap = cv2.VideoCapture(str(path))
            try:
                best = 0
                for frac in (0.2, 0.5, 0.8):
                    i = int(cap.get(7) * frac)
                    cap.set(1, i)
                    ok, im = cap.read()
                    if not ok:
                        continue
                    result = model.predict(
                        im, conf=0.36, imgsz=640, rect=False, verbose=False
                    )[0]
                    score = max(result.boxes.conf.tolist(), default=0)
                    if score > best:
                        best, frame, image = score, i, im
                if best:
                    file = out / (path.stem + ".jpg")
                    if not cv2.imwrite(str(file), image):
                        raise OSError(file)
                    writer.writerow([file.name, path, frame, best])
            finally:
                cap.release()


if __name__ == "__main__":
    main()
