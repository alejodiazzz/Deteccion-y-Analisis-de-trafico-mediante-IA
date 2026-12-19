from types import SimpleNamespace
import csv
import numpy as np
import pytest
from vtia.application import incident_review as ir


class FakeVideo:
    def __init__(self):
        self.i = 0
        self.closed = False

    def get(self, prop):
        return 4 if prop == ir.cv2.CAP_PROP_FPS else 6

    def grab(self):
        self.i += 1
        return self.i <= 6

    def retrieve(self):
        return True, self.i

    def release(self):
        self.closed = True


class FakeDetector:
    def __init__(self, threshold, active):
        self.threshold = threshold
        self.active = active

    def predict(self, images, conf, **kwargs):
        assert conf == self.threshold
        for frame in images:
            hit = frame in self.active
            yield SimpleNamespace(
                boxes=SimpleNamespace(
                    xyxy=np.array([[0, 0, 10, 10]] if hit else []),
                    conf=np.array([0.95] if hit else []),
                )
            )


def test_offline_review_independent_sequences(tmp_path, monkeypatch):
    cap = FakeVideo()
    monkeypatch.setattr(ir.cv2, "VideoCapture", lambda _: cap)
    models = {
        "accident": FakeDetector(0.36, [1, 2, 3, 4, 5, 6]),
        "rollover": FakeDetector(0.086, [1, 2, 4, 5, 6]),
    }
    report = ir.review("clip.mp4", models, tmp_path)
    assert cap.closed
    assert report["samples"] == 6
    assert report["review"] == {"accident": 1, "rollover": 1}
    with (tmp_path / "clip.csv").open() as f:
        assert [
            (r["task"], r["frame"]) for r in csv.DictReader(f) if r["review"] == "1"
        ] == [("accident", "2"), ("rollover", "5")]


@pytest.mark.parametrize("kwargs", [{"hz": 0}, {"conf": 1.5}, {"rollover_conf": -1}])
def test_invalid_review_settings(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ir.review("bad.mp4", {}, tmp_path, **kwargs)
