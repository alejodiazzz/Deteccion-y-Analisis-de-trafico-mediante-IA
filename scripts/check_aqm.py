"""E10 regression acceptance criteria, separate from inference."""

import json
from pathlib import Path
import cv2
import numpy as np


def main():
    (video,) = Path("..").glob("AQMJ*.mp4")
    root = Path("outputs/aqm_strict")

    def read(suffix):
        return json.loads((root / (video.stem + suffix)).read_text())

    events = read(".incidents.json")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    impact = 13.0
    try:
        if len(events) != 1:
            raise ValueError(f"Expected one event, got {len(events)}")
        e = events[0]
        x, y, r, b = e["box"]
        delay = round(e["confirmed"] - impact, 3)
        if not (
            0 <= delay < 2
            and x <= 300 <= r
            and y <= 320 <= b
            and "accident" in e["tasks"]
        ):
            raise ValueError("Incorrect time, location or type")
        panels = []
        for t, caption in [
            (e["start"], "Aproximacion"),
            (impact, "Impacto aprox."),
            (e["confirmed"], "Confirmacion"),
        ]:
            cap.set(1, round(t * fps))
            ok, im = cap.read()
            if not ok:
                raise OSError(video)
            if t == e["confirmed"]:
                for key, color in [
                    ("box", (40, 215, 255)),
                    ("supporting_box", (105, 255, 65)),
                ]:
                    if key in e:
                        l0, t0, r0, b0 = map(round, e[key])
                        cv2.rectangle(im, (l0, t0), (r0, b0), color, 2)
            cut = im[160:480, 100:550].copy()
            cut[:42] = [37, 28, 19]
            cv2.putText(
                cut,
                f"{caption}   {t:.2f} s",
                (12, 29),
                0,
                0.76,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            panels.append(cut)
        if not cv2.imwrite(str(root / "evidencia.jpg"), np.hstack(panels)):
            raise OSError(root)
        print("E10 OK", delay, "s")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
