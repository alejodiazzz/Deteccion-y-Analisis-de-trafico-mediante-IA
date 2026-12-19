"""Reproducible synthetic fixture for the metric and road-risk pipeline."""

import csv
import io
from pathlib import Path

from vtia.application.ground_metrics import export
from vtia.domain.ground_plane import GroundPlane


def example():
    cfg = dict(
        camera="synthetic_only",
        resolution=[640, 480],
        pixels=[[0, 0], [600, 0], [600, 400], [0, 400]],
        meters=[[0, 0], [60, 0], [60, 40], [0, 40]],
        risk=dict(
            limit_kmh=30,
            contact_m=2,
            horizon_s=6,
            ttc_s=1.5,
            pet_s=1.5,
            brake_m_s2=4,
            headway_s=2,
            lane=dict(start=[0, 10], end=[60, 10], width_m=3.5),
            zone=dict(center=[40, 25], radius_m=1),
        ),
    )
    plane = GroundPlane.fit(cfg, (640, 480))
    with io.StringIO(newline="") as f:
        w = csv.writer(f)
        w.writerow("frame seconds id vehicle confidence left top right bottom".split())
        for i in range(13):
            t = i / 4
            positions = [
                (min(3 + 10 * t, 13), 10),
                (16, 10),
                (32 + 8 * t, 25),
                (40, 9 + 8 * t),
            ]
            for idx, (x, y) in enumerate(positions, 1):
                w.writerow(
                    [i, t, idx, "car", 1, 10 * x - 6, 10 * y - 14, 10 * x + 6, 10 * y]
                )
        return plane, f.getvalue().encode()


def main(folder=Path("outputs/risk_demo")):
    folder.mkdir(parents=True, exist_ok=True)
    plane, data = example()
    tracks = folder / "synthetic.csv"
    tracks.write_bytes(data)
    return export(tracks, plane, 4, 4, folder)


if __name__ == "__main__":
    print(main())
