from scripts.temporal_accidents import Temporal, features
from vtia.domain.classes import RoadClass
from vtia.domain.models import Detection


def scene(widths, missing=None, speed=10):
    frames = []
    for i,w in enumerate(widths):
        x = min(i, 3)*speed
        frames.append([] if i == missing else [
            Detection(i, RoadClass.CAR, .9, (x-w/2, 0, x+w/2, 40), 7)])
    return {"frames": frames, "fps": 5}


def test_sustained_shape_change_after_motion():
    x, candidates = features(scene([40]*3 + [70]*4))
    assert candidates == {7: (1.2, 1.75)}
    assert Temporal()(x).isfinite()


def test_ignore_jitter_missing_track_and_stationary_objects():
    assert not features(scene([40]*3 + [70] + [40]*3))[1]
    assert not features(scene([40]*3 + [70]*4, missing=2))[1]
    assert not features(scene([40]*3 + [70]*4, speed=0))[1]
    assert not features(scene([40]*10))[1]
