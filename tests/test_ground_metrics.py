import csv
import io
import pytest

from vtia.application.ground_metrics import measure
from vtia.domain.ground_plane import GroundPlane

SIZE = (640, 480)


# Independent synthetic camera. Scale changes with longitudinal position.
def pixel(x, y):
    return (320 + 20 * x / (1 + y / 40), 440 - 16 * y / (1 + y / 40))


WORLD = [[-8, 0], [8, 0], [8, 40], [-8, 40]]
CAL = dict(
    camera="synthetic",
    resolution=list(SIZE),
    pixels=[list(pixel(*p)) for p in WORLD],
    meters=WORLD,
)


def test_project_and_roundtrip():
    plane = GroundPlane.fit(CAL, SIZE)
    saved = GroundPlane.load(plane.dump(), SIZE)
    assert saved.project(*pixel(2, 12)) == pytest.approx((2, 12), abs=1e-5)
    assert saved.project(*pixel(10, 12)) is None


@pytest.mark.parametrize(
    "px",
    [
        [[0, 0], [1, 1], [2, 2], [3, 3]],
        [[10, 10], [20, 10], [10, 20], [10, 10]],
        [[10, 10], [100, 100], [100, 10], [10, 100]],
        [[1, 1], [10, 1], [10, 10], [1, float("nan")]],
        [[1, 1], [10, 1], [10, 10], [1, 900]],
    ],
)
def test_reject_bad_calibration(px):
    with pytest.raises(ValueError):
        GroundPlane.fit(dict(CAL, pixels=px), SIZE)


def test_wrong_size():
    with pytest.raises(ValueError):
        GroundPlane.fit(CAL, (320, 240))


def tracks(points):
    raw = io.StringIO()
    w = csv.writer(raw)
    w.writerow("frame seconds id vehicle confidence left top right bottom".split())
    for i, idx, x, y in points:
        u, v = pixel(x, y)
        w.writerow([i, i / 4, idx, "car", 0.9, u - 12, v - 20, u + 12, v])
    raw.seek(0)
    return raw


def run(points):
    positions, pairs = io.StringIO(), io.StringIO()
    stats = measure(tracks(points), GroundPlane.fit(CAL, SIZE), 4, 4, positions, pairs)
    return (
        stats,
        list(csv.DictReader(io.StringIO(positions.getvalue()))),
        list(csv.DictReader(io.StringIO(pairs.getvalue()))),
    )


def test_two_vehicles_perspective():
    stats, rows, pairs = run(
        [(i, j, x, 5 + 2.5 * i) for i in range(9) for j, x in [(1, -2), (2, 3)]]
    )
    assert stats == dict(observations=18, inside=18, speeds=14, distances=9)
    assert all(float(r["distance_m"]) == pytest.approx(5) for r in pairs)
    assert all(
        float(r["speed_kmh"]) == pytest.approx(36) for r in rows if r["speed_kmh"]
    )


def test_exits_gaps_and_different_ids():
    stats, rows, pairs = run(
        [
            (0, 1, 1, 1),
            (1, 1, 1, 2),
            (2, 1, 10, 3),
            (3, 1, 1, 4),
            (4, 1, 1, 5),
            (8, 1, 1, 8),
            (9, 2, 1, 9),
        ]
    )
    assert stats["inside"] == 6 and stats["speeds"] == 0 and pairs == []


def test_stationary_is_zero():
    _, rows, _ = run([(i, 1, 0, 10) for i in range(4)])
    assert rows[0]["speed_kmh"] == ""
    assert float(rows[-1]["speed_kmh"]) == 0


def test_same_frame_duplicate_id_rejected():
    with pytest.raises(ValueError):
        run([(0, 1, 0, 10), (0, 1, 2, 12)])


def test_cli_review_calibrated(tmp_path, monkeypatch):
    from vtia.application import incident_review as ir, incident_tracks
    from types import SimpleNamespace
    import numpy as np

    raw = tracks(
        [(i, j, x, 5 + 2.5 * i) for i in range(9) for j, x in [(1, -2), (2, 3)]]
    ).getvalue()
    cfg = tmp_path / "plane.yaml"
    cfg.write_text(GroundPlane.fit(CAL, SIZE).dump())

    class Capture:
        def get(self, key):
            return {3: 640, 4: 480, 5: 4, 7: 9}[key]

        def release(self):
            pass

    class Model:
        def predict(self, images, **kwargs):
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(xyxy=np.array([]), conf=np.array([]))
                )
                for _ in images
            ]

    def tracked(source, model, fps, stride, path):
        path.write_text(raw)
        yield list(enumerate(range(9)))

    monkeypatch.setattr(ir.cv2, "VideoCapture", lambda _: Capture())
    monkeypatch.setattr(incident_tracks, "track_batches", tracked)
    summary = ir.review(
        "cam.mp4",
        {"vehicle": Model(), "accident": Model(), "rollover": Model()},
        tmp_path,
        calibration=cfg,
    )
    assert summary["ground"]["speeds"] == 14
    assert summary["ground"]["distances"] == 9
    assert (tmp_path / "ground/cam.camera.yaml").is_file()
    assert summary["incidents"] == 0


def test_redundant_reference():
    config = dict(
        CAL, pixels=CAL["pixels"] + [list(pixel(0, 20))], meters=WORLD + [[0, 20]]
    )
    assert GroundPlane.fit(config, SIZE).rms_m < 0.0001
    config["meters"][-1] = [150, 200]
    with pytest.raises(ValueError):
        GroundPlane.fit(config, SIZE)
